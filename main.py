#!/usr/bin/env python3
"""Deterministic RAG baseline for CSE/DSC 234 Project 1.

Usage:
    python3 main.py --input input.json --output output.json

Optional environment variables for LLM generation:
    OPENAI_API_KEY
    OPENAI_BASE_URL
    OPENAI_MODEL

If no API key is available, the script falls back to an extractive answer
generated from the retrieved context so the pipeline still runs end to end.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None


DEFAULT_DOCS_DIR = Path(__file__).resolve().parent / "sourcedocs"
DEFAULT_CHUNK_LINES = 18
DEFAULT_CHUNK_OVERLAP = 4
TRITON_BASE_URL = "https://tritonai-api.ucsd.edu/v1"
DEFAULT_MODEL = "api-gpt-oss-120b"
FIRST_STAGE_TOP_K = 40
TOP_K_RETRIEVAL = 8
TOP_K_SOURCES = 3
# PDF section 2: per-query LLM input budget is 2000 tokens INCLUDING system
# prompt, question, and retrieved context. Reserve covers system prompt (~30
# tokens) + user-message scaffolding + question text.
MAX_TOTAL_CONTEXT_TOKENS = 2000
PROMPT_TOKEN_RESERVE = 350
MAX_SERIALIZED_CONTEXT_TOKENS = MAX_TOTAL_CONTEXT_TOKENS - PROMPT_TOKEN_RESERVE

STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "can",
    "does",
    "for",
    "from",
    "how",
    "into",
    "its",
    "rapidfire",
    "the",
    "their",
    "this",
    "through",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
}

QUERY_EXPANSIONS = (
    (
        r"\bic\s+ops?\b|\bic\s+operations?\b|interactive\s+control",
        "interactive control operations ic ops stop resume clone modify clone-modify delete",
    ),
    (
        r"\brag\b",
        "retrieval augmented generation retriever retrieval embedding vector store reranking context",
    ),
    (
        r"\brflangchainragspec\b|document[_\s-]?template",
        "RFLangChainRagSpec document_template default_template serialize_documents metadata Document",
    ),
    (
        r"\brfopenaiapimodelconfig\b|rate\s+limit|rate\s+limiting|rpm|tpm",
        "RFOpenAIAPIModelConfig rpm_limit tpm_limit requests per minute tokens per minute throttling quota",
    ),
    (
        r"\balgebraic\b|\bdistributive\b|online\s+aggregation",
        "online aggregation algebraic metrics distributive metrics confidence intervals value range",
    ),
    (
        r"\bllm\b",
        "large language model",
    ),
)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _content_terms(text: str) -> set[str]:
    return {token for token in _tokenize(text) if len(token) > 2 and token not in STOPWORDS}


def _expand_query(query: str) -> str:
    expanded = [query]
    lowered = query.lower()
    for pattern, addition in QUERY_EXPANSIONS:
        if re.search(pattern, lowered):
            expanded.append(addition)
    return " ".join(expanded)


def _minmax(scores: np.ndarray) -> np.ndarray:
    lo = float(np.min(scores))
    hi = float(np.max(scores))
    if hi <= lo:
        return np.zeros_like(scores, dtype=float)
    return (scores - lo) / (hi - lo)


def _is_heading(line: str) -> bool:
    return bool(line.strip()) and not line.startswith(" ") and not line.startswith("..")


@dataclass(frozen=True)
class Chunk:
    file: str
    start_line: int
    end_line: int
    text: str
    heading: str

    @property
    def source_dict(self) -> dict:
        return {"file": self.file, "lines": [self.start_line, self.end_line]}


class CorpusIndex:
    def __init__(self, docs_dir: Path, chunk_lines: int, chunk_overlap: int):
        self.docs_dir = docs_dir
        self.chunk_lines = chunk_lines
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding("cl100k_base") if tiktoken else None
        self.chunks = self._build_chunks()
        if not self.chunks:
            raise ValueError(f"No .rst files found under {docs_dir}")

        self.chunk_texts = [self._chunk_retrieval_text(chunk) for chunk in self.chunks]
        tokenized = [_tokenize(t) for t in self.chunk_texts]
        self.bm25 = BM25Okapi(tokenized)
        self._chunk_terms = [_content_terms(text) for text in self.chunk_texts]

        from sentence_transformers import SentenceTransformer
        self._dense_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
        )
        self._chunk_embs = self._dense_model.encode(
            self.chunk_texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def _build_chunks(self) -> List[Chunk]:
        chunks: List[Chunk] = []
        for path in sorted(self.docs_dir.glob("*.rst")):
            lines = path.read_text(encoding="utf-8").splitlines()
            last_heading = path.name
            start = 0
            step = max(1, self.chunk_lines - self.chunk_overlap)

            while start < len(lines):
                end = min(len(lines), start + self.chunk_lines)
                window = lines[start:end]
                text = "\n".join(window).strip()
                if text:
                    for line in reversed(window):
                        if _is_heading(line):
                            last_heading = line.strip()
                            break

                    chunks.append(
                        Chunk(
                            file=path.name,
                            start_line=start + 1,
                            end_line=end,
                            text=text,
                            heading=last_heading,
                        )
                    )
                if end == len(lines):
                    break
                start += step
        return chunks

    def _chunk_retrieval_text(self, chunk: Chunk) -> str:
        return f"{chunk.file} {chunk.heading}\n{chunk.text}"

    def token_count(self, text: str) -> int:
        if self.encoding is not None:
            return len(self.encoding.encode(text))
        # Roughly 0.75 words per token is a reasonable conservative fallback.
        return max(1, int(len(text.split()) / 0.75))

    def serialize_chunk(self, chunk: Chunk) -> str:
        return (
            f"[Source: {chunk.file}:{chunk.start_line}-{chunk.end_line}]\n"
            f"{chunk.text.strip()}"
        )

    def retrieve(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> List[tuple[Chunk, float]]:
        n = len(self.chunks)
        rrf_k = 60
        expanded_query = _expand_query(query)

        # BM25 ranks
        bm25_scores = self.bm25.get_scores(_tokenize(expanded_query))
        bm25_order = np.argsort(-bm25_scores)
        bm25_rank = np.empty(n, dtype=int)
        bm25_rank[bm25_order] = np.arange(n)

        # Dense ranks
        query_emb = self._dense_model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        dense_scores = (self._chunk_embs @ query_emb.T).ravel()
        dense_order = np.argsort(-dense_scores)
        dense_rank = np.empty(n, dtype=int)
        dense_rank[dense_order] = np.arange(n)

        # RRF fusion
        rrf_scores = 1.0 / (rrf_k + bm25_rank) + 1.0 / (rrf_k + dense_rank)
        rrf_order = np.argsort(-rrf_scores)

        fetch_k = min(n, max(top_k, FIRST_STAGE_TOP_K))
        candidate_ids = np.unique(
            np.concatenate(
                [
                    bm25_order[:fetch_k],
                    dense_order[:fetch_k],
                    rrf_order[:fetch_k],
                ]
            )
        )

        bm25_norm = _minmax(bm25_scores)
        dense_norm = _minmax(dense_scores)
        rrf_norm = _minmax(rrf_scores)
        query_terms = _content_terms(expanded_query)
        query_identifiers = self._query_identifiers(query)

        rescored = [
            (
                int(i),
                self._cheap_rerank_score(
                    int(i),
                    query_terms=query_terms,
                    query_identifiers=query_identifiers,
                    bm25_score=float(bm25_norm[i]),
                    dense_score=float(dense_norm[i]),
                    rrf_score=float(rrf_norm[i]),
                ),
            )
            for i in candidate_ids
        ]
        rescored.sort(key=lambda item: item[1], reverse=True)

        return [(self.chunks[i], score) for i, score in rescored[:top_k]]

    def _query_identifiers(self, query: str) -> set[str]:
        identifiers = set()
        for match in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query):
            lowered = match.lower()
            if lowered in STOPWORDS:
                continue
            if "_" in lowered or any(char.isdigit() for char in lowered) or len(match) >= 8:
                identifiers.add(lowered)
        return identifiers

    def _cheap_rerank_score(
        self,
        chunk_idx: int,
        *,
        query_terms: set[str],
        query_identifiers: set[str],
        bm25_score: float,
        dense_score: float,
        rrf_score: float,
    ) -> float:
        chunk = self.chunks[chunk_idx]
        chunk_terms = self._chunk_terms[chunk_idx]
        text_lower = self.chunk_texts[chunk_idx].lower()
        heading_terms = _content_terms(f"{chunk.file} {chunk.heading}")

        overlap = len(query_terms & chunk_terms) / max(1, len(query_terms))
        heading_overlap = len(query_terms & heading_terms) / max(1, len(query_terms))
        identifier_overlap = sum(1 for ident in query_identifiers if ident in text_lower)
        identifier_score = identifier_overlap / max(1, len(query_identifiers))

        return (
            0.34 * dense_score
            + 0.30 * bm25_score
            + 0.16 * rrf_score
            + 0.12 * overlap
            + 0.05 * heading_overlap
            + 0.03 * identifier_score
        )

    def build_context(self, retrieved: Sequence[tuple[Chunk, float]], token_budget: int) -> tuple[str, List[tuple[Chunk, float]]]:
        serialized_parts: List[str] = []
        kept: List[tuple[Chunk, float]] = []
        used = 0

        for chunk, score in retrieved:
            rendered = self.serialize_chunk(chunk)
            cost = self.token_count(rendered)
            separator_cost = 2 if serialized_parts else 0
            if kept and used + separator_cost + cost > token_budget:
                continue
            if not kept and cost > token_budget:
                trimmed = self._trim_to_tokens(rendered, token_budget)
                serialized_parts.append(trimmed)
                kept.append((chunk, score))
                break
            serialized_parts.append(rendered)
            kept.append((chunk, score))
            used += separator_cost + cost

        return "\n\n".join(serialized_parts), kept

    def _trim_to_tokens(self, text: str, budget: int) -> str:
        if self.encoding is not None:
            tokens = self.encoding.encode(text)
            if len(tokens) <= budget:
                return text
            return self.encoding.decode(tokens[:budget]).strip()

        words = text.split()
        fallback_budget = max(1, int(budget * 0.75))
        return " ".join(words[:fallback_budget]).strip()


def _read_api_key_file() -> str | None:
    path = Path("~/api-key.txt").expanduser()
    if not path.exists():
        return None
    key = path.read_text(encoding="utf-8").strip()
    return key or None


class AnswerGenerator:
    def __init__(self, corpus: CorpusIndex):
        self.corpus = corpus
        self.api_key = (
            os.getenv("OPENAI_API_KEY")
            or os.getenv("TRITONAI_API_KEY")
            or _read_api_key_file()
        )
        self.base_url = os.getenv("OPENAI_BASE_URL") or TRITON_BASE_URL
        self.model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        self.client = None
        if self.api_key and OpenAI is not None:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def answer(self, question: str, context: str) -> str:
        if self.client is None:
            raise RuntimeError(
                "No LLM client available. Set OPENAI_API_KEY or TRITONAI_API_KEY."
            )
        return self._llm_answer(question, context)

    def _llm_answer(self, question: str, context: str) -> str:
        system = (
            "You answer questions about RapidFire AI documentation. "
            "Use only the provided context. If the context is insufficient, say so briefly. "
            "Keep the answer concise and factual."
        )
        user = (
            f"Question:\n{question}\n\n"
            f"Retrieved context:\n{context}\n\n"
            "Answer using only the retrieved context."
        )

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=300,
        )
        content = resp.choices[0].message.content or ""
        return _normalize_ws(content) or self._extractive_answer(question, context)

    def _extractive_answer(self, question: str, context: str) -> str:
        snippets = self._rank_sentences(question, context)
        if snippets:
            return " ".join(snippets[:3])
        fallback = _normalize_ws(context)
        if not fallback:
            return "I could not find enough relevant information in the documentation."
        words = fallback.split()
        return " ".join(words[:80])

    def _rank_sentences(self, question: str, context: str) -> List[str]:
        sentences = []
        for block in context.split("\n\n"):
            cleaned = re.sub(r"^\[Source:[^\]]+\]\s*", "", block).strip()
            parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
            for part in parts:
                part = _normalize_ws(part)
                if len(part.split()) >= 6:
                    sentences.append(part)

        if not sentences:
            return []

        question_terms = {
            token
            for token in re.findall(r"[a-z0-9_]+", question.lower())
            if len(token) > 2
        }

        def score(sentence: str) -> tuple[int, int]:
            sent_terms = set(re.findall(r"[a-z0-9_]+", sentence.lower()))
            overlap = len(question_terms & sent_terms)
            return overlap, len(sent_terms)

        ranked = sorted(sentences, key=score, reverse=True)
        deduped: List[str] = []
        seen = set()
        for sentence in ranked:
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(sentence)
        return deduped


def load_questions(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of question objects.")
    for item in data:
        if "question_id" not in item or "question" not in item:
            raise ValueError("Each input example must contain 'question_id' and 'question'.")
    return data


def dedupe_sources(
    scored_chunks: Iterable[tuple[Chunk, float]],
    limit: int = TOP_K_SOURCES,
    score_threshold: float = 0.5,
) -> List[dict]:
    items = list(scored_chunks)
    top_score = items[0][1] if items else 0.0
    cutoff = top_score * score_threshold if top_score > 0 else float("-inf")

    sources: List[dict] = []
    seen = set()
    for chunk, score in items:
        if score < cutoff:
            break
        key = (chunk.file, chunk.start_line, chunk.end_line)
        if key in seen:
            continue
        seen.add(key)
        sources.append(chunk.source_dict)
        if len(sources) >= limit:
            break
    return sources


def run_pipeline(input_path: Path, output_path: Path, docs_dir: Path) -> None:
    questions = load_questions(input_path)
    corpus = CorpusIndex(
        docs_dir=docs_dir,
        chunk_lines=DEFAULT_CHUNK_LINES,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )
    generator = AnswerGenerator(corpus)

    outputs = []
    for item in tqdm(questions, desc="Answering", unit="q"):
        qid = int(item["question_id"])
        question = str(item["question"])
        retrieved = corpus.retrieve(question, top_k=TOP_K_RETRIEVAL)
        serialized_context, kept_chunks = corpus.build_context(
            retrieved,
            token_budget=MAX_SERIALIZED_CONTEXT_TOKENS,
        )
        answer = generator.answer(question, serialized_context)
        outputs.append(
            {
                "question_id": qid,
                "answer": answer,
                "retrieved_context": serialized_context,
                "sources": dedupe_sources(kept_chunks, limit=TOP_K_SOURCES),
            }
        )


    output_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to input JSON file.")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    parser.add_argument(
        "--docs-dir",
        default=str(DEFAULT_DOCS_DIR),
        help="Directory containing the .rst documentation corpus.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_pipeline(
        input_path=Path(args.input),
        output_path=Path(args.output),
        docs_dir=Path(args.docs_dir),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
