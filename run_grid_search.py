#!/usr/bin/env python3
"""RapidFire AI grid search over RAG chunking + retrieval knobs.

Companion to run_experiments.py. Where run_experiments.py varies retriever
family (BM25 / dense / hybrid) x reranker on/off, this script holds the
retrieval stack fixed at main.py's BM25 + cross-encoder pipeline and instead
sweeps the chunking and retrieval-numerics knobs:

    TARGET_CHUNK_TOKENS, TOP_K_RETRIEVAL, TOP_K_SOURCES,
    FIRST_STAGE_TOP_K, MAX_SECTION_TOKENS, CHUNK_OVERLAP_TOKENS

Defaults to a 2^6 = 64-cell full factorial. The CHUNK_OVERLAP_TOKENS knob is
new: it post-processes the section-aware chunker output to prepend a token-
trimmed tail of the previous chunk onto each chunk within a section, so we
can A/B test whether overlap improves retrieval recall without hurting
generation faithfulness.

Example:
    export TRITONAI_API_KEY="$(cat ~/api-key.txt)"
    python -m run_grid_search \
        --validation validation-set-golden-qa-pairs.json \
        --experiment-name p1-grid-64

Smoke test (no RapidFire, runs preprocess inline on first N rows for two
corner cells):
    python -m run_grid_search --smoke-test 2

Pickling note: the per-cell preprocess closures live in grid_helpers (not in
this module's __main__) so dill in Ray workers can resolve them. Run as
``python -m run_grid_search`` so this module's __module__ is
``run_grid_search`` (importable) rather than ``__main__``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
METRICS_DIR = ROOT / "Metrics"
if str(METRICS_DIR) not in sys.path:
    sys.path.insert(0, str(METRICS_DIR))

# Ray actors do not inherit sys.path mutations; only env vars. Push ROOT (for
# grid_helpers + rag_helpers + main) and METRICS_DIR (for project1_eval) onto
# PYTHONPATH so workers can import them.
_existing_pythonpath = os.environ.get("PYTHONPATH", "")
_pythonpath_entries = _existing_pythonpath.split(os.pathsep) if _existing_pythonpath else []
for _path in (str(ROOT), str(METRICS_DIR)):
    if _path not in _pythonpath_entries:
        _pythonpath_entries.insert(0, _path)
os.environ["PYTHONPATH"] = os.pathsep.join(_pythonpath_entries)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRITON_BASE_URL = "https://tritonai-api.ucsd.edu/v1"

from Metrics.rapidfire_integration_example import (
    sample_accumulate_metrics_fn,
    sample_compute_metrics_fn,
)
from grid_helpers import make_preprocess_fn


# Default 2^6 = 64-cell full factorial. Overridable via --grid-axes.
DEFAULT_GRID_AXES: dict[str, list[int]] = {
    "TARGET_CHUNK_TOKENS":   [150, 500],
    "TOP_K_RETRIEVAL":       [3, 8],
    "TOP_K_SOURCES":         [1, 2],
    "FIRST_STAGE_TOP_K":     [15, 50],
    "MAX_SECTION_TOKENS":    [400, 1000],
    "CHUNK_OVERLAP_TOKENS":  [0, 80],
}

GRID_AXIS_ORDER = (
    "TARGET_CHUNK_TOKENS",
    "TOP_K_RETRIEVAL",
    "TOP_K_SOURCES",
    "FIRST_STAGE_TOP_K",
    "MAX_SECTION_TOKENS",
    "CHUNK_OVERLAP_TOKENS",
)


@dataclass(frozen=True)
class Cell:
    target_chunk_tokens: int
    top_k_retrieval: int
    top_k_sources: int
    first_stage_top_k: int
    max_section_tokens: int
    chunk_overlap_tokens: int

    @property
    def name(self) -> str:
        return (
            f"tct{self.target_chunk_tokens}"
            f"_topk{self.top_k_retrieval}"
            f"_src{self.top_k_sources}"
            f"_fstk{self.first_stage_top_k}"
            f"_mst{self.max_section_tokens}"
            f"_ovr{self.chunk_overlap_tokens}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation",
        default="validation-set-golden-qa-pairs.json",
        help="Validation JSON with question, reference_answer, and source_evidence.",
    )
    parser.add_argument(
        "--docs-dir",
        default="sourcedocs",
        help="Directory containing the RapidFire documentation corpus as .rst files.",
    )
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parser.add_argument(
        "--experiment-name",
        default=f"p1-grid-{timestamp}",
        help="RapidFire experiment name.",
    )
    parser.add_argument(
        "--experiments-path",
        default="logs/rapidfire_grid_experiments",
        help="Artifact directory used by RapidFire.",
    )
    # Default results path includes a timestamp so back-to-back runs do not
    # clobber each other; we expect to compare across grids over time.
    parser.add_argument(
        "--results-json",
        default=f"logs/rapidfire_grid_results_{timestamp}.json",
        help="Where to write the run_evals summary JSON.",
    )
    parser.add_argument(
        "--cells-json",
        default=None,
        help=(
            "Where to write the run_id -> knob mapping. "
            "Defaults to <results-json>'s sibling with suffix _cells.json."
        ),
    )
    parser.add_argument(
        "--generator-model",
        default="api-gpt-oss-120b",
        help="TritonAI chat model used for generation.",
    )
    parser.add_argument(
        "--judge-model",
        default="api-gpt-oss-120b",
        help="TritonAI chat model used for judge evaluation.",
    )
    parser.add_argument(
        "--triton-api-key-file",
        default="~/api-key.txt",
        help="Path to the TritonAI API key file on DataHub.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=4,
        help="RapidFire run_evals num_shards.",
    )
    parser.add_argument(
        "--num-actors",
        type=int,
        default=4,
        help="RapidFire run_evals num_actors.",
    )
    parser.add_argument(
        "--cpus-per-actor",
        type=float,
        default=2.0,
        help="CPUs reserved per Ray actor.",
    )
    parser.add_argument(
        "--gpus-per-actor",
        type=float,
        default=0.0,
        help="GPUs per actor; default 0 since Datahub is CPU-only.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Per-config eval batch size.",
    )
    parser.add_argument(
        "--rpm-limit",
        type=int,
        default=500,
        help="OpenAI-compatible request-per-minute limit for throttling.",
    )
    parser.add_argument(
        "--tpm-limit",
        type=int,
        default=500_000,
        help="OpenAI-compatible token-per-minute limit for throttling.",
    )
    parser.add_argument(
        "--grid-axes",
        default=None,
        help=(
            "Optional JSON object overriding the default grid axes, e.g. "
            '\'{"TARGET_CHUNK_TOKENS":[150,300,500],"TOP_K_RETRIEVAL":[3,5,8]}\'. '
            "Unspecified axes fall back to the defaults."
        ),
    )
    parser.add_argument(
        "--smoke-test",
        type=int,
        default=0,
        help=(
            "If > 0, skip RapidFire and run two corner cells inline on the "
            "first N validation rows for sanity checking."
        ),
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=0,
        help=(
            "If > 0, take only the first N cells of the grid. Useful for "
            "smaller comparison runs without re-editing the axes."
        ),
    )
    return parser.parse_args()


def resolve_grid_axes(args: argparse.Namespace) -> dict[str, list[int]]:
    axes = {k: list(v) for k, v in DEFAULT_GRID_AXES.items()}
    if args.grid_axes:
        override = json.loads(args.grid_axes)
        for k, v in override.items():
            if k not in axes:
                raise SystemExit(f"Unknown grid axis: {k}")
            axes[k] = [int(x) for x in v]
    return axes


def build_cells(axes: dict[str, list[int]]) -> list[Cell]:
    levels = [axes[name] for name in GRID_AXIS_ORDER]
    cells: list[Cell] = []
    for combo in itertools.product(*levels):
        cells.append(
            Cell(
                target_chunk_tokens=combo[0],
                top_k_retrieval=combo[1],
                top_k_sources=combo[2],
                first_stage_top_k=combo[3],
                max_section_tokens=combo[4],
                chunk_overlap_tokens=combo[5],
            )
        )
    return cells


def resolve_triton_api_key(args: argparse.Namespace) -> tuple[str, str]:
    env_key = os.getenv("TRITONAI_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip(), "TRITONAI_API_KEY"
    openai_env_key = os.getenv("OPENAI_API_KEY")
    if openai_env_key and openai_env_key.strip():
        return openai_env_key.strip(), "OPENAI_API_KEY"
    key_path = Path(args.triton_api_key_file).expanduser()
    if key_path.exists():
        file_key = key_path.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key, str(key_path)
    raise SystemExit(
        "TritonAI API key not found.\n"
        "Set TRITONAI_API_KEY, or OPENAI_API_KEY, or provide a readable "
        f"key file via --triton-api-key-file (current: {key_path})."
    )


def require_rapidfire():
    try:
        from rapidfireai import Experiment
        from rapidfireai.automl import (
            RFGridSearch,
            RFLangChainRagSpec,
            RFOpenAIAPIModelConfig,
        )
    except ImportError as exc:
        raise SystemExit(
            "RapidFire AI is not installed in this environment.\n"
            "Install and initialize it first:\n"
            "  pip install rapidfireai\n"
            "  rapidfireai init --evals\n"
        ) from exc
    return Experiment, RFGridSearch, RFLangChainRagSpec, RFOpenAIAPIModelConfig


def maybe_patch_datahub() -> None:
    try:
        from Discussion.rapidfireai_datahub_compat import patch_rapidfireai_for_datahub
    except ImportError:
        return
    try:
        patch_rapidfireai_for_datahub()
    except Exception:
        pass


def load_eval_dataset(validation_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(validation_path.read_text(encoding="utf-8"))
    dataset = []
    for item in raw:
        spans = [
            (span["file"], int(span["lines"][0]), int(span["lines"][1]))
            for span in item["source_evidence"]
        ]
        dataset.append(
            {
                "question_id": int(item["question_id"]),
                "query": str(item["question"]),
                "reference_answer": str(item["reference_answer"]),
                "ground_truth_spans": spans,
            }
        )
    return dataset


def postprocess_batch(batch: dict[str, list]) -> dict[str, list]:
    return batch


def build_minimal_rag_spec(docs_dir: Path, RFLangChainRagSpec: Any) -> Any:
    """Tiny RFLangChainRagSpec just to satisfy RFOpenAIAPIModelConfig wiring.

    The per-cell preprocess_fn bypasses ``rag.get_context()`` entirely (same
    pattern as run_experiments.py), so the retriever / reranker passed here
    never actually run at retrieval time. We pass a BM25-only retriever with
    no reranker as the lightest legal value.
    """
    from langchain_community.retrievers import BM25Retriever

    from rag_helpers import render_doc
    from run_experiments import RSTChunkLoader

    documents = RSTChunkLoader(docs_dir=docs_dir).load()
    retriever = BM25Retriever.from_documents(documents, k=1)
    return RFLangChainRagSpec(
        retriever=retriever,
        reranker_cfg=None,
        document_template=render_doc,
    )


def build_eval_configs(
    args: argparse.Namespace,
    cells: list[Cell],
    RFGridSearch: Any,
    RFLangChainRagSpec: Any,
    RFOpenAIAPIModelConfig: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY is required for RapidFire generation and judge evaluation."
        )

    rag = build_minimal_rag_spec(Path(args.docs_dir), RFLangChainRagSpec)

    base_configs: list[dict[str, Any]] = []
    cell_records: list[dict[str, Any]] = []
    for cell in cells:
        openai_cfg = RFOpenAIAPIModelConfig(
            client_config={
                "api_key": api_key,
                "max_retries": 2,
                "base_url": TRITON_BASE_URL,
            },
            model_config={
                "model": args.generator_model,
                "temperature": 0.0,
                "max_completion_tokens": 600,
            },
            rpm_limit=args.rpm_limit,
            tpm_limit=args.tpm_limit,
            rag=rag,
            prompt_manager=None,
        )
        preprocess_fn = make_preprocess_fn(
            docs_dir=str(args.docs_dir),
            target_chunk_tokens=cell.target_chunk_tokens,
            max_section_tokens=cell.max_section_tokens,
            overlap_tokens=cell.chunk_overlap_tokens,
            top_k_retrieval=cell.top_k_retrieval,
            first_stage_top_k=cell.first_stage_top_k,
            top_k_sources=cell.top_k_sources,
        )
        base_configs.append(
            {
                "pipeline": openai_cfg,
                "batch_size": args.batch_size,
                "preprocess_fn": preprocess_fn,
                "postprocess_fn": postprocess_batch,
                "compute_metrics_fn": sample_compute_metrics_fn,
                "accumulate_metrics_fn": sample_accumulate_metrics_fn,
                "online_strategy_kwargs": {
                    "strategy_name": "normal",
                    "confidence_level": 0.95,
                    "use_fpc": True,
                },
            }
        )
        cell_records.append({"name": cell.name, "knobs": asdict(cell)})

    grid = RFGridSearch(configs=base_configs)
    return grid.get_runs(seed=42), cell_records


def create_experiment(name: str, experiments_path: str, Experiment: Any) -> Any:
    for path_kw in ("experiment_path", "experiments_path"):
        try:
            return Experiment(
                experiment_name=name,
                mode="evals",
                **{path_kw: experiments_path},
            )
        except TypeError as exc:
            if path_kw not in str(exc):
                raise
    return Experiment(experiment_name=name, mode="evals")


def summarize_results(
    results: dict[int, Any],
    cell_records: list[dict[str, Any]],
) -> dict[str, Any]:
    serializable_runs: dict[str, Any] = {}
    best_run: dict[str, Any] | None = None
    best_score = float("-inf")

    # Run-id ordering from RFGridSearch matches the order configs were passed,
    # which matches cell order. Pair them up so each saved run carries its
    # knob values inline (in addition to the cells.json companion file).
    sorted_run_ids = sorted(results.keys())
    for idx, run_id in enumerate(sorted_run_ids):
        payload = results[run_id]
        batch_outputs, cumulative = payload
        metrics = cumulative if isinstance(cumulative, dict) else {}
        knobs = cell_records[idx]["knobs"] if idx < len(cell_records) else None
        cell_name = cell_records[idx]["name"] if idx < len(cell_records) else None
        serializable_runs[str(run_id)] = {
            "cell_name": cell_name,
            "knobs": knobs,
            "metrics": metrics,
            "batch_output_keys": sorted(batch_outputs.keys())
            if isinstance(batch_outputs, dict)
            else [],
        }
        score = metrics.get("Generation_Score_3_released", {}).get("value")
        if score is None:
            score = metrics.get("Retrieval Score", {}).get("value", float("-inf"))
        if score is not None and score > best_score:
            best_score = score
            best_run = {
                "run_id": run_id,
                "cell_name": cell_name,
                "knobs": knobs,
                "score": score,
                "metrics": metrics,
            }

    return {"best_run": best_run, "runs": serializable_runs}


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def run_smoke_test(args: argparse.Namespace, dataset: list[dict[str, Any]]) -> int:
    """Inline preprocess + AnswerGenerator on two corner cells, no RapidFire."""
    from main import AnswerGenerator
    from grid_helpers import _get_index

    sample = dataset[: args.smoke_test]
    if not sample:
        print("No validation rows to smoke-test.")
        return 1

    corner_cells = [
        Cell(150, 3, 1, 15, 400, 0),
        Cell(500, 8, 2, 50, 1000, 80),
    ]

    for cell in corner_cells:
        print(f"\n=== Smoke cell: {cell.name} ===")
        corpus = _get_index(
            str(args.docs_dir),
            cell.target_chunk_tokens,
            cell.max_section_tokens,
            cell.chunk_overlap_tokens,
        )
        generator: Any = None
        try:
            generator = AnswerGenerator(corpus)
        except Exception as exc:
            print(f"  (skipping generator: {exc})")
        for row in sample:
            retrieved = corpus.retrieve(
                row["query"],
                top_k=cell.top_k_retrieval,
                first_stage_top_k=cell.first_stage_top_k,
            )
            from main import MAX_SERIALIZED_CONTEXT_TOKENS
            from main import dedupe_sources

            ctx, kept = corpus.build_context(
                retrieved, token_budget=MAX_SERIALIZED_CONTEXT_TOKENS
            )
            sources = dedupe_sources(kept, limit=cell.top_k_sources)
            n_ctx_tokens = corpus.token_count(ctx)
            print(f"  qid={row['question_id']}  ctx_tokens={n_ctx_tokens}  sources={len(sources)}")
            print(f"    top retrieved: {[(c.file, c.start_line, c.end_line) for c, _ in retrieved[:3]]}")
            assert n_ctx_tokens <= MAX_SERIALIZED_CONTEXT_TOKENS, "context exceeded budget"
            assert len(sources) <= cell.top_k_sources, "sources exceeded TOP_K_SOURCES"
            if generator is not None:
                try:
                    answer = generator.answer(row["query"], ctx)
                    print(f"    answer[:120]: {answer[:120]!r}")
                except Exception as exc:
                    print(f"    (generator error: {exc})")
    print("\nSmoke test OK.")
    return 0


def main() -> int:
    args = parse_args()
    maybe_patch_datahub()
    if not os.getenv("JUDGE_BASE_URL"):
        os.environ["JUDGE_BASE_URL"] = TRITON_BASE_URL
    if not os.getenv("JUDGE_MODEL"):
        os.environ["JUDGE_MODEL"] = args.judge_model

    axes = resolve_grid_axes(args)
    cells = build_cells(axes)
    if args.max_cells > 0:
        cells = cells[: args.max_cells]
    print(f"Grid: {len(cells)} cells across axes:")
    for k in GRID_AXIS_ORDER:
        print(f"  {k}: {axes[k]}")

    validation_path = Path(args.validation)
    dataset = load_eval_dataset(validation_path)
    print(f"Loaded {len(dataset)} validation examples.")

    if args.smoke_test > 0:
        return run_smoke_test(args, dataset)

    Experiment, RFGridSearch, RFLangChainRagSpec, RFOpenAIAPIModelConfig = require_rapidfire()
    api_key, key_source = resolve_triton_api_key(args)
    if not os.getenv("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = api_key

    configs, cell_records = build_eval_configs(
        args, cells, RFGridSearch, RFLangChainRagSpec, RFOpenAIAPIModelConfig
    )

    print(f"Using TritonAI base URL: {TRITON_BASE_URL}")
    print(f"TritonAI key source: {key_source}")
    print(f"Generator model: {args.generator_model}")
    print(f"Judge model: {args.judge_model}")
    print(f"Prepared {len(configs)} RapidFire configs (RFGridSearch).")

    # Persist the cell -> knob mapping up front, so even if run_evals dies we
    # still have the grid manifest for post-hoc analysis.
    cells_json_path = Path(
        args.cells_json
        or str(Path(args.results_json).with_suffix("")) + "_cells.json"
    )
    ensure_parent(cells_json_path)
    cells_json_path.write_text(
        json.dumps(
            {
                "experiment_name": args.experiment_name,
                "axes": axes,
                "generator_model": args.generator_model,
                "judge_model": args.judge_model,
                "cells": cell_records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote cell manifest to {cells_json_path}")

    experiment = create_experiment(
        name=args.experiment_name,
        experiments_path=args.experiments_path,
        Experiment=Experiment,
    )
    results = experiment.run_evals(
        config_group=configs,
        dataset=dataset,
        num_shards=args.num_shards,
        num_actors=args.num_actors,
        cpus_per_actor=args.cpus_per_actor,
        gpus_per_actor=args.gpus_per_actor,
        seed=42,
    )

    summary = summarize_results(results, cell_records)
    output_path = Path(args.results_json)
    ensure_parent(output_path)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    best = summary["best_run"]
    if best:
        print(
            f"Best run: {best['run_id']} "
            f"cell={best['cell_name']} "
            f"score={best['score']:.4f}"
        )
    print(f"Saved results summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
