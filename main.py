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
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None


DEFAULT_DOCS_DIR = Path("sourcedocs")
DEFAULT_CHUNK_LINES = 18
DEFAULT_CHUNK_OVERLAP = 4
TRITON_BASE_URL = "https://tritonai-api.ucsd.edu/v1"
DEFAULT_MODEL = "moonshotai.kimi-k2.5"
TOP_K_RETRIEVAL = 8
TOP_K_SOURCES = 5
MAX_TOTAL_CONTEXT_TOKENS = 2000
PROMPT_TOKEN_RESERVE = 350
MAX_SERIALIZED_CONTEXT_TOKENS = MAX_TOTAL_CONTEXT_TOKENS - PROMPT_TOKEN_RESERVE


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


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

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.chunk_texts = [self._chunk_retrieval_text(chunk) for chunk in self.chunks]
        self.matrix = self.vectorizer.fit_transform(self.chunk_texts)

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

    def retrieve(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> List[Chunk]:
        query_vec = self.vectorizer.transform([query])
        scores = (self.matrix @ query_vec.T).toarray().ravel()
        ranked = np.argsort(-scores)
        out: List[Chunk] = []
        for idx in ranked[:top_k]:
            if scores[idx] <= 0:
                continue
            out.append(self.chunks[int(idx)])
        if out:
            return out

        # Extremely defensive fallback if the query vector is fully OOV.
        return self.chunks[: min(top_k, len(self.chunks))]

    def build_context(self, retrieved: Sequence[Chunk], token_budget: int) -> tuple[str, List[Chunk]]:
        serialized_parts: List[str] = []
        kept: List[Chunk] = []
        used = 0

        for chunk in retrieved:
            rendered = self.serialize_chunk(chunk)
            cost = self.token_count(rendered)
            separator_cost = 2 if serialized_parts else 0
            if kept and used + separator_cost + cost > token_budget:
                continue
            if not kept and cost > token_budget:
                trimmed = self._trim_to_tokens(rendered, token_budget)
                serialized_parts.append(trimmed)
                kept.append(chunk)
                break
            serialized_parts.append(rendered)
            kept.append(chunk)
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


class AnswerGenerator:
    def __init__(self, corpus: CorpusIndex):
        self.corpus = corpus
        self.api_key = os.getenv("OPENAI_API_KEY") or os.getenv("TRITONAI_API_KEY")
        self.base_url = os.getenv("OPENAI_BASE_URL") or TRITON_BASE_URL
        self.model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        self.client = None
        if self.api_key and OpenAI is not None:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def answer(self, question: str, context: str) -> str:
        if self.client is not None:
            try:
                return self._llm_answer(question, context)
            except Exception as exc:
                print(f"[WARN] LLM call failed, falling back to extractive: {exc}")
        return self._extractive_answer(question, context)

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


def dedupe_sources(chunks: Iterable[Chunk], limit: int = TOP_K_SOURCES) -> List[dict]:
    sources: List[dict] = []
    seen = set()
    for chunk in chunks:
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
