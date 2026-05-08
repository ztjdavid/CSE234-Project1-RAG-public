"""Picklable helpers for run_grid_search.py.

Anything captured by a RapidFire/Ray actor closure must be importable from a
real module name (not "__main__"). This file plays the same role for
run_grid_search.py that rag_helpers.py plays for run_experiments.py.

Owns:
  * ``OverlapCorpusIndex`` — subclass of main.CorpusIndex that injects optional
    paragraph-level chunk overlap before BM25 indexing and accepts
    ``first_stage_top_k`` per call instead of reading the module constant.
  * ``apply_chunk_overlap`` — pure function that turns a chunk list into an
    overlap-augmented chunk list. ``overlap_tokens=0`` is identity.
  * ``_get_index`` — module-level cache (per Ray actor process) keyed by the
    chunking triplet so we build at most 8 indexes per actor for a 64-cell
    grid (instead of 64).
  * ``make_preprocess_fn`` — closure factory that mirrors main.py's BM25 +
    cross-encoder retrieval and serializes ``retrieved_context`` identically
    so the LLM judge scores faithfulness on the same string format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Sequence

import numpy as np

from main import (
    Chunk,
    CorpusIndex,
    MAX_SERIALIZED_CONTEXT_TOKENS,
    _expand_query,
    _tokenize,
    build_rst_chunks,
    dedupe_sources,
)
from rag_helpers import _build_prompts, normalize_batch


def apply_chunk_overlap(
    chunks: Sequence[Chunk],
    overlap_tokens: int,
    encoding,
) -> List[Chunk]:
    """Prepend the tail of the previous chunk onto each chunk within a section.

    Grouping is by ``(file, heading)`` so overlap stays inside a topical unit
    (we never bleed text across an RST section boundary). Within a group, in
    original order:

    * The first chunk is unchanged.
    * For each subsequent chunk, take the last paragraph of the previous chunk;
      if it exceeds ``overlap_tokens``, token-trim from the front. Prepend the
      trimmed tail to the current chunk's text and back-shift ``start_line`` by
      the line count of the prepended tail (clamped to the previous chunk's
      ``start_line``).

    ``overlap_tokens == 0`` returns the input unchanged.
    Output length always equals input length.
    """
    if overlap_tokens <= 0 or not chunks:
        return list(chunks)

    def _token_len(s: str) -> int:
        if encoding is not None:
            return len(encoding.encode(s))
        return max(1, int(len(s.split()) / 0.75))

    def _trim_tail_to_budget(text: str) -> str:
        if _token_len(text) <= overlap_tokens:
            return text
        if encoding is not None:
            toks = encoding.encode(text)
            return encoding.decode(toks[-overlap_tokens:])
        # No encoding: trim by words assuming ~0.75 words/token.
        words = text.split()
        keep = max(1, int(overlap_tokens * 0.75))
        return " ".join(words[-keep:])

    out: List[Chunk] = []
    prev: Chunk | None = None
    prev_key: tuple[str, str] | None = None

    for chunk in chunks:
        key = (chunk.file, chunk.heading)
        if prev is None or key != prev_key:
            out.append(chunk)
        else:
            paragraphs = [p for p in prev.text.split("\n\n") if p.strip()]
            tail = paragraphs[-1] if paragraphs else prev.text
            tail = _trim_tail_to_budget(tail).rstrip()
            if tail:
                new_text = tail + "\n\n" + chunk.text
                overlap_lines = tail.count("\n") + 1
                new_start = max(prev.start_line, chunk.start_line - overlap_lines)
                out.append(
                    Chunk(
                        file=chunk.file,
                        start_line=new_start,
                        end_line=chunk.end_line,
                        text=new_text,
                        heading=chunk.heading,
                    )
                )
            else:
                out.append(chunk)
        prev = chunk
        prev_key = key

    return out


class OverlapCorpusIndex(CorpusIndex):
    """CorpusIndex subclass that supports chunk overlap and per-call FIRST_STAGE_TOP_K.

    Two changes vs. the parent:
      1. ``_build_chunks`` post-processes ``build_rst_chunks`` output through
         ``apply_chunk_overlap`` so BM25 indexing sees overlap-augmented text.
      2. ``retrieve`` accepts ``first_stage_top_k`` as a parameter instead of
         reading ``main.FIRST_STAGE_TOP_K`` (which would otherwise force every
         grid cell to use the same pool size).
    """

    def __init__(
        self,
        docs_dir: Path,
        target_chunk_tokens: int,
        max_section_tokens: int,
        overlap_tokens: int,
    ):
        self._overlap_tokens = int(overlap_tokens)
        super().__init__(
            docs_dir=docs_dir,
            target_chunk_tokens=target_chunk_tokens,
            max_section_tokens=max_section_tokens,
        )

    def _build_chunks(self) -> List[Chunk]:
        base = build_rst_chunks(
            self.docs_dir,
            target_chunk_tokens=self.target_chunk_tokens,
            max_section_tokens=self.max_section_tokens,
        )
        return apply_chunk_overlap(base, self._overlap_tokens, self.encoding)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        first_stage_top_k: int = 30,
    ) -> List[tuple[Chunk, float]]:
        # Verbatim mirror of main.CorpusIndex.retrieve, with FIRST_STAGE_TOP_K
        # replaced by the per-call ``first_stage_top_k`` argument.
        n = len(self.chunks)
        expanded_query = _expand_query(query)

        bm25_scores = self.bm25.get_scores(_tokenize(expanded_query))
        fetch_k = min(n, max(top_k, first_stage_top_k))
        candidate_ids = np.argsort(-bm25_scores)[:fetch_k]

        pairs = [(query, self.chunk_texts[int(i)]) for i in candidate_ids]
        rerank_scores = self._reranker.predict(pairs, show_progress_bar=False)

        scored = sorted(
            zip((int(i) for i in candidate_ids), (float(s) for s in rerank_scores)),
            key=lambda item: item[1],
            reverse=True,
        )
        return [(self.chunks[i], score) for i, score in scored[:top_k]]


# Per-process cache. Ray actors are separate processes, so each populates its
# own copy. Keyed by the chunking triplet (TARGET_CHUNK_TOKENS,
# MAX_SECTION_TOKENS, CHUNK_OVERLAP_TOKENS) — the only knobs that affect the
# chunk set or the BM25/cross-encoder index. retrieval-time knobs
# (top_k, first_stage_top_k) and reporting knobs (top_k_sources) reuse a
# cached index for free.
_INDEX_CACHE: dict[tuple[str, int, int, int], OverlapCorpusIndex] = {}


def _get_index(
    docs_dir: str,
    target_chunk_tokens: int,
    max_section_tokens: int,
    overlap_tokens: int,
) -> OverlapCorpusIndex:
    key = (docs_dir, int(target_chunk_tokens), int(max_section_tokens), int(overlap_tokens))
    cached = _INDEX_CACHE.get(key)
    if cached is None:
        cached = OverlapCorpusIndex(
            docs_dir=Path(docs_dir),
            target_chunk_tokens=target_chunk_tokens,
            max_section_tokens=max_section_tokens,
            overlap_tokens=overlap_tokens,
        )
        _INDEX_CACHE[key] = cached
    return cached


def make_preprocess_fn(
    docs_dir: str,
    target_chunk_tokens: int,
    max_section_tokens: int,
    overlap_tokens: int,
    top_k_retrieval: int,
    first_stage_top_k: int,
    top_k_sources: int,
) -> Callable[[Any, Any, Any], dict[str, list]]:
    """Build a per-cell preprocess_fn closure.

    Captures one knob combination by value. The closure is dill-picklable for
    Ray actors because this factory lives in ``grid_helpers`` (not ``__main__``).
    """
    docs_dir_str = str(docs_dir)
    tct = int(target_chunk_tokens)
    mst = int(max_section_tokens)
    ovr = int(overlap_tokens)
    top_k = int(top_k_retrieval)
    fstk = int(first_stage_top_k)
    top_k_src = int(top_k_sources)

    def preprocess_fn(batch: Any, rag: Any, prompt_manager: Any) -> dict[str, list]:
        b = normalize_batch(batch)
        queries = [str(q) for q in b["query"]]
        corpus = _get_index(docs_dir_str, tct, mst, ovr)

        serialized_context: list[str] = []
        retrieved_spans: list[list[tuple[str, int, int]]] = []
        sources_per_q: list[list[dict]] = []

        for query in queries:
            retrieved = corpus.retrieve(
                query, top_k=top_k, first_stage_top_k=fstk
            )
            ctx, kept = corpus.build_context(
                retrieved, token_budget=MAX_SERIALIZED_CONTEXT_TOKENS
            )
            serialized_context.append(ctx)
            sources = dedupe_sources(kept, limit=top_k_src)
            sources_per_q.append(sources)
            retrieved_spans.append(
                [
                    (str(s["file"]), int(s["lines"][0]), int(s["lines"][1]))
                    for s in sources
                ]
            )

        return {
            "prompts": _build_prompts(queries, serialized_context),
            "serialized_context": serialized_context,
            # Alias so downstream consumers that look for "retrieved_context"
            # see the same string the LLM judge faithfulness-scores against.
            "retrieved_context": serialized_context,
            "retrieved_spans": retrieved_spans,
            "sources": sources_per_q,
            **b,
        }

    return preprocess_fn
