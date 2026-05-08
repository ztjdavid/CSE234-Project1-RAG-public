#!/usr/bin/env python3
"""Run main.py's pipeline with grid-search-winner knobs.

Produces a validation_output_*.json in the same schema as main.py's run_pipeline,
so `Metrics/run_judge.py --model claude-sonnet-4-6` can score it apples-to-apples
against the prior bm25_ce_ctx5_src1 baseline (which was also judged by sonnet).

Usage:
    export TRITONAI_API_KEY="$(cat ~/api-key.txt)"
    python run_grid_winner.py
    python Metrics/run_judge.py \
        --output logs/validation_output_grid_winner.json \
        --validation validation-set-golden-qa-pairs.json \
        --model claude-sonnet-4-6
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from grid_helpers import OverlapCorpusIndex
from main import (
    MAX_SERIALIZED_CONTEXT_TOKENS,
    AnswerGenerator,
    dedupe_sources,
    load_questions,
)


# Balanced winner from the 64-cell grid (mean of retrieval + gen).
WINNER = {
    "target_chunk_tokens":   150,
    "max_section_tokens":    1000,
    "chunk_overlap_tokens":  0,
    "top_k_retrieval":       8,
    "first_stage_top_k":     15,
    "top_k_sources":         1,
}


def main() -> int:
    docs_dir = Path("sourcedocs")
    validation_path = Path("validation-set-golden-qa-pairs.json")
    output_path = Path("logs/validation_output_grid_winner.json")

    questions = load_questions(validation_path)
    print(f"Loaded {len(questions)} questions.")
    print(f"Knobs: {WINNER}")

    corpus = OverlapCorpusIndex(
        docs_dir=docs_dir,
        target_chunk_tokens=WINNER["target_chunk_tokens"],
        max_section_tokens=WINNER["max_section_tokens"],
        overlap_tokens=WINNER["chunk_overlap_tokens"],
    )
    print(f"Built corpus with {len(corpus.chunks)} chunks.")

    generator = AnswerGenerator(corpus)

    outputs = []
    for item in tqdm(questions, desc="Answering", unit="q"):
        qid = int(item["question_id"])
        question = str(item["question"])
        retrieved = corpus.retrieve(
            question,
            top_k=WINNER["top_k_retrieval"],
            first_stage_top_k=WINNER["first_stage_top_k"],
        )
        ctx, kept = corpus.build_context(retrieved, token_budget=MAX_SERIALIZED_CONTEXT_TOKENS)
        answer = generator.answer(question, ctx)
        outputs.append({
            "question_id": qid,
            "answer": answer,
            "retrieved_context": ctx,
            "sources": dedupe_sources(kept, limit=WINNER["top_k_sources"]),
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(outputs, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(outputs)} answers to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
