#!/usr/bin/env python3
"""Deterministic RAG baseline for CSE/DSC 234 Project 1.

Usage:
    python main.py \
        --input input.json \
        --output output.json \
        --corpus-dir sourcedocs \
        --apikey-txt ~/api-key.txt \
        --generation-model api-gpt-oss-120b

The script expects a TritonAI/OpenAI-compatible API key file through
--apikey-txt. Environment variables are accepted only as a local fallback.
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
# Sections shorter than MAX_SECTION_TOKENS stay as a single chunk so that the
# whole topical unit travels together. Longer sections are paragraph-packed
# into chunks of ~TARGET_CHUNK_TOKENS.
TARGET_CHUNK_TOKENS = 150
MAX_SECTION_TOKENS = 1000
TRITON_BASE_URL = "https://tritonai-api.ucsd.edu/v1"
DEFAULT_MODEL = "api-gpt-oss-120b"
FIRST_STAGE_TOP_K = 15
TOP_K_RETRIEVAL = 8
TOP_K_SOURCES = 1
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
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


def _expand_query(query: str) -> str:
    expanded = [query]
    lowered = query.lower()
    for pattern, addition in QUERY_EXPANSIONS:
        if re.search(pattern, lowered):
            expanded.append(addition)
    return " ".join(expanded)


_RST_UNDERLINE_CHARS = set("=-~^\"'*+#:.`")


def _is_rst_underline(line: str) -> bool:
    stripped = line.strip()
    if len(stripped) < 3:
        return False
    char = stripped[0]
    if char not in _RST_UNDERLINE_CHARS:
        return False
    return all(c == char for c in stripped)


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


def _token_count_with(text: str, encoding) -> int:
    if encoding is not None:
        return len(encoding.encode(text))
    return max(1, int(len(text.split()) / 0.75))


def _extract_sections(lines: List[str], filename: str) -> List[dict]:
    """Split an RST file into [heading + body] sections.

    A section runs from a heading line to the line before the next heading
    (any level — we treat all headings as section boundaries for chunking).
    Content before the first heading is its own section keyed by filename.
    """
    n = len(lines)
    heading_idxs: List[tuple[int, str]] = []
    i = 0
    while i < n - 1:
        text_line = lines[i]
        under_line = lines[i + 1]
        # Headings sit at column 0; skip indented lines so `...` and other
        # underline-shaped characters inside code blocks don't count.
        if (
            text_line
            and not text_line[:1].isspace()
            and text_line.strip()
            and not under_line[:1].isspace()
            and _is_rst_underline(under_line)
        ):
            heading_idxs.append((i, text_line.strip()))
            i += 2
        else:
            i += 1

    sections: List[dict] = []
    if not heading_idxs:
        sections.append({"heading": filename, "start_line": 1, "end_line": n, "lines": lines})
        return sections

    first = heading_idxs[0][0]
    if first > 0 and any(line.strip() for line in lines[:first]):
        sections.append({
            "heading": filename,
            "start_line": 1,
            "end_line": first,
            "lines": lines[:first],
        })

    for j, (idx, text) in enumerate(heading_idxs):
        end = heading_idxs[j + 1][0] if j + 1 < len(heading_idxs) else n
        sections.append({
            "heading": text,
            "start_line": idx + 1,
            "end_line": end,
            "lines": lines[idx:end],
        })
    return sections


def _chunk_section(
    section: dict,
    filename: str,
    target_chunk_tokens: int,
    max_section_tokens: int,
    encoding,
) -> List[Chunk]:
    text = "\n".join(section["lines"]).strip()
    if not text:
        return []
    if _token_count_with(text, encoding) <= max_section_tokens:
        return [Chunk(
            file=filename,
            start_line=section["start_line"],
            end_line=section["end_line"],
            text=text,
            heading=section["heading"],
        )]
    return _split_section_by_paragraph(section, filename, target_chunk_tokens, encoding)


def _split_section_by_paragraph(
    section: dict,
    filename: str,
    target_chunk_tokens: int,
    encoding,
) -> List[Chunk]:
    """Greedy-pack paragraphs into chunks of ~target_chunk_tokens.

    Paragraphs are blank-line separated. Each chunk records the precise
    line span it covers in the original file so that source citations
    remain accurate.
    """
    lines = section["lines"]
    base = section["start_line"]  # 1-indexed line of lines[0]
    heading = section["heading"]

    paragraphs: List[tuple[int, int]] = []  # (start, end) indices into `lines`, end exclusive
    i = 0
    while i < len(lines):
        while i < len(lines) and not lines[i].strip():
            i += 1
        ps = i
        while i < len(lines) and lines[i].strip():
            i += 1
        if ps < i:
            paragraphs.append((ps, i))

    chunks: List[Chunk] = []
    cur_start: int | None = None
    cur_end: int = 0
    cur_pieces: List[str] = []
    cur_tokens = 0

    def flush() -> None:
        nonlocal cur_start, cur_end, cur_pieces, cur_tokens
        if cur_start is None or not cur_pieces:
            cur_start, cur_end, cur_pieces, cur_tokens = None, 0, [], 0
            return
        chunks.append(Chunk(
            file=filename,
            start_line=base + cur_start,
            end_line=base + cur_end - 1,
            text="\n\n".join(cur_pieces).strip(),
            heading=heading,
        ))
        cur_start, cur_end, cur_pieces, cur_tokens = None, 0, [], 0

    for ps, pe in paragraphs:
        para = "\n".join(lines[ps:pe])
        ptokens = _token_count_with(para, encoding)
        if cur_pieces and cur_tokens + ptokens > target_chunk_tokens:
            flush()
        if cur_start is None:
            cur_start = ps
        cur_end = pe
        cur_pieces.append(para)
        cur_tokens += ptokens
        if cur_tokens >= target_chunk_tokens:
            flush()
    flush()
    return chunks


def build_rst_chunks(
    docs_dir: Path,
    target_chunk_tokens: int = TARGET_CHUNK_TOKENS,
    max_section_tokens: int = MAX_SECTION_TOKENS,
) -> List[Chunk]:
    """Section-aware RST chunker shared by main.py and run_experiments.py.

    Short sections (<= max_section_tokens) stay whole; long sections are
    paragraph-packed into ~target_chunk_tokens-sized chunks. Each Chunk
    carries the precise (file, start_line, end_line) span of the source.
    """
    encoding = tiktoken.get_encoding("cl100k_base") if tiktoken else None
    chunks: List[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.rst")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for section in _extract_sections(lines, path.name):
            chunks.extend(
                _chunk_section(
                    section,
                    path.name,
                    target_chunk_tokens,
                    max_section_tokens,
                    encoding,
                )
            )
    return chunks


class CorpusIndex:
    def __init__(
        self,
        docs_dir: Path,
        target_chunk_tokens: int = TARGET_CHUNK_TOKENS,
        max_section_tokens: int = MAX_SECTION_TOKENS,
    ):
        self.docs_dir = docs_dir
        self.target_chunk_tokens = target_chunk_tokens
        self.max_section_tokens = max_section_tokens
        self.encoding = tiktoken.get_encoding("cl100k_base") if tiktoken else None
        self.chunks = self._build_chunks()
        if not self.chunks:
            raise ValueError(f"No .rst files found under {docs_dir}")

        self.chunk_texts = [self._chunk_retrieval_text(chunk) for chunk in self.chunks]
        tokenized = [_tokenize(t) for t in self.chunk_texts]
        self.bm25 = BM25Okapi(tokenized)

        from sentence_transformers import CrossEncoder
        self._reranker = CrossEncoder(RERANKER_MODEL, device="cpu")

    def _build_chunks(self) -> List[Chunk]:
        return build_rst_chunks(
            self.docs_dir,
            target_chunk_tokens=self.target_chunk_tokens,
            max_section_tokens=self.max_section_tokens,
        )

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
        expanded_query = _expand_query(query)

        bm25_scores = self.bm25.get_scores(_tokenize(expanded_query))
        fetch_k = min(n, max(top_k, FIRST_STAGE_TOP_K))
        candidate_ids = np.argsort(-bm25_scores)[:fetch_k]

        # Cross-encoder rerank: use the raw query (not the expanded one) since
        # the model is trained on natural-language pairs; expansion noise hurts.
        pairs = [(query, self.chunk_texts[int(i)]) for i in candidate_ids]
        rerank_scores = self._reranker.predict(pairs, show_progress_bar=False)

        scored = sorted(
            zip((int(i) for i in candidate_ids), (float(s) for s in rerank_scores)),
            key=lambda item: item[1],
            reverse=True,
        )
        return [(self.chunks[i], score) for i, score in scored[:top_k]]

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


def _read_api_key_file(path: Path | str | None) -> str | None:
    if path is None:
        return None
    path = Path(path).expanduser()
    if not path.exists():
        return None
    key = path.read_text(encoding="utf-8").strip()
    return key or None


class AnswerGenerator:
    def __init__(
        self,
        corpus: CorpusIndex,
        api_key_path: Path | None,
        model: str,
        base_url: str = TRITON_BASE_URL,
    ):
        self.corpus = corpus
        self.api_key = (
            _read_api_key_file(api_key_path)
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("TRITONAI_API_KEY")
        )
        self.base_url = os.getenv("OPENAI_BASE_URL") or base_url
        self.model = model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        self.client = None
        if self.api_key and OpenAI is not None:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def answer(self, question: str, context: str) -> str:
        if self.client is None:
            raise RuntimeError(
                "No LLM client available. Pass --apikey-txt pointing to the "
                "TritonAI gateway key file, or install the openai package."
            )
        return self._llm_answer(question, context)

    def _llm_answer(self, question: str, context: str) -> str:
        system = (
            "You answer questions about RapidFire AI documentation using only the "
            "retrieved context. Be thorough: cover every aspect of the question that "
            "the context supports. If the question asks about a list (parameters, "
            "options, operations, modes, return values, etc.), enumerate every item "
            "the context mentions along with its description. Do not omit details "
            "that are present in the context. Do not add information that is not in "
            "the context. If the context is insufficient to answer, say so briefly."
        )
        user = (
            f"Question:\n{question}\n\n"
            f"Retrieved context:\n{context}\n\n"
            "Answer using only the retrieved context. Be complete."
        )

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=600,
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


def run_pipeline(
    input_path: Path,
    output_path: Path,
    docs_dir: Path,
    api_key_path: Path | None,
    generation_model: str,
    base_url: str,
) -> None:
    questions = load_questions(input_path)
    corpus = CorpusIndex(
        docs_dir=docs_dir,
        target_chunk_tokens=TARGET_CHUNK_TOKENS,
        max_section_tokens=MAX_SECTION_TOKENS,
    )
    generator = AnswerGenerator(
        corpus,
        api_key_path=api_key_path,
        model=generation_model,
        base_url=base_url,
    )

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


    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to input JSON file.")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    parser.add_argument(
        "--corpus-dir",
        default=str(DEFAULT_DOCS_DIR),
        help="Directory containing the .rst documentation corpus.",
    )
    parser.add_argument(
        "--docs-dir",
        dest="corpus_dir",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--apikey-txt",
        default="~/api-key.txt",
        help="Path to the TritonAI gateway API key text file.",
    )
    parser.add_argument(
        "--generation-model",
        default=DEFAULT_MODEL,
        help="TritonAI gateway model id for answer generation.",
    )
    parser.add_argument(
        "--base-url",
        default=TRITON_BASE_URL,
        help="OpenAI-compatible TritonAI gateway base URL.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_pipeline(
        input_path=Path(args.input),
        output_path=Path(args.output),
        docs_dir=Path(args.corpus_dir),
        api_key_path=Path(args.apikey_txt).expanduser(),
        generation_model=args.generation_model,
        base_url=args.base_url,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
