#!/usr/bin/env python3
"""RapidFire experiment runner for CSE/DSC 234 Project 1.

This script launches a small but reportable multi-config RAG sweep over the
RapidFire AI documentation corpus. It is intended to be a practical starting
point for Section 5.3 experimentation, while [main.py] remains the deterministic
final pipeline for Section 5.2.

Example:
    export TRITONAI_API_KEY="$(cat ~/api-key.txt)"
    python3 run_experiments.py \
      --validation validation-set-golden-qa-pairs.json \
      --experiment-name p1-baseline

Model selection example:
    export TRITONAI_API_KEY="$(cat ~/api-key.txt)"
    python3 run_experiments.py \
      --generator-model <triton-chat-model> \
      --judge-model <triton-chat-model> \
      --experiment-name p1-triton-baseline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
METRICS_DIR = ROOT / "Metrics"
if str(METRICS_DIR) not in sys.path:
    sys.path.insert(0, str(METRICS_DIR))

# Ray actors do not inherit sys.path mutations from the driver; they only
# inherit env vars. Push METRICS_DIR onto PYTHONPATH so imports like
# `from project1_eval import ...` (used by Metrics/rapidfire_integration_example.py)
# resolve inside the worker processes.
_existing_pythonpath = os.environ.get("PYTHONPATH", "")
_pythonpath_entries = _existing_pythonpath.split(os.pathsep) if _existing_pythonpath else []
if str(METRICS_DIR) not in _pythonpath_entries:
    os.environ["PYTHONPATH"] = os.pathsep.join([str(METRICS_DIR), *_pythonpath_entries])

TRITON_BASE_URL = "https://tritonai-api.ucsd.edu/v1"

from Metrics.rapidfire_integration_example import (
    sample_accumulate_metrics_fn,
    sample_compute_metrics_fn,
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
    parser.add_argument(
        "--experiment-name",
        default=f"p1-rag-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        help="RapidFire experiment name.",
    )
    parser.add_argument(
        "--experiments-path",
        default="logs/rapidfire_experiments",
        help="Artifact directory used by RapidFire.",
    )
    parser.add_argument(
        "--results-json",
        default="logs/rapidfire_results.json",
        help="Where to write the returned run_evals summary JSON.",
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
    return parser.parse_args()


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


def configure_triton_judge_env(api_key: str, judge_model: str) -> None:
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["JUDGE_BASE_URL"] = TRITON_BASE_URL
    os.environ["JUDGE_MODEL"] = judge_model


def require_rapidfire():
    try:
        from rapidfireai import Experiment
        from rapidfireai.automl import (
            RFGridSearch,
            RFLangChainRagSpec,
            RFOpenAIAPIModelConfig,
        )
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "RapidFire AI is not installed in this environment.\n"
            "Install and initialize it first:\n"
            "  pip install rapidfireai\n"
            "  rapidfireai init --evals\n"
        ) from exc
    return Experiment, RFGridSearch, RFLangChainRagSpec, RFOpenAIAPIModelConfig


def require_reranker_class() -> Any:
    """Resolve the CrossEncoderReranker class via RapidFire's registry."""
    try:
        from rapidfireai.evals.utils.constants import RERANKER_CLASS_REGISTRY
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "RapidFire reranker registry is unavailable; reinstall rapidfireai."
        ) from exc
    cls = RERANKER_CLASS_REGISTRY.get("CrossEncoderReranker")
    if cls is None:  # pragma: no cover
        raise SystemExit(
            "CrossEncoderReranker is not registered in this rapidfireai build."
        )
    return cls


def require_langchain():
    try:
        from langchain_core.documents import Document
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "LangChain/HuggingFace integration packages are missing. "
            "Check requirements.txt and your active virtual environment."
        ) from exc
    return Document, HuggingFaceEmbeddings


def maybe_patch_datahub() -> None:
    try:
        from Discussion.rapidfireai_datahub_compat import patch_rapidfireai_for_datahub
    except ImportError:
        return
    try:
        patch_rapidfireai_for_datahub()
    except Exception:
        # The script still works fine without notebook/UI patching.
        pass


EMBEDDING_MODELS: dict[str, str] = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge":    "BAAI/bge-small-en-v1.5",
}

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

# Final number of chunks the LLM sees. Reranker variants over-retrieve and
# narrow back to this same final count for a fair comparison.
FINAL_TOP_K = 5
RERANKER_PRE_TOP_K = 12


@dataclass(frozen=True)
class ExperimentConfig:
    """One cell in the chunking x embedding x reranker grid."""

    name: str
    chunk_lines: int
    chunk_overlap: int
    embedding_key: str       # key into EMBEDDING_MODELS
    use_reranker: bool


# 2 chunk sizes x 2 embedding models x 2 reranker on/off = 8 configs.
# Matches the PDF tip: "RFGridSearch over chunking sizes, embedding models,
# and rerankers". search_type is held at "similarity"; FINAL_TOP_K=5 across
# the board so each config sends the same chunk count to the generator.
def _build_experiment_configs() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    for chunk_lines, chunk_overlap, chunk_tag in [(20, 4, "small"), (40, 8, "medium")]:
        for emb_key in EMBEDDING_MODELS:
            for use_reranker in (False, True):
                rerank_tag = "rerank" if use_reranker else "norerank"
                configs.append(
                    ExperimentConfig(
                        name=f"{chunk_tag}-{emb_key}-{rerank_tag}",
                        chunk_lines=chunk_lines,
                        chunk_overlap=chunk_overlap,
                        embedding_key=emb_key,
                        use_reranker=use_reranker,
                    )
                )
    return configs


EXPERIMENT_CONFIGS: list[ExperimentConfig] = _build_experiment_configs()


class RSTChunkLoader:
    """LangChain-compatible loader that emits pre-chunked RST documents.

    We chunk by line ranges instead of characters so the retrieved metadata maps
    cleanly to the project scoring format: {"file": ..., "lines": [start, end]}.
    """

    def __init__(self, docs_dir: str | Path, chunk_lines: int, chunk_overlap: int):
        self.docs_dir = Path(docs_dir)
        self.chunk_lines = chunk_lines
        self.chunk_overlap = chunk_overlap

    def load(self) -> list:
        Document, _ = require_langchain()
        docs = []
        step = max(1, self.chunk_lines - self.chunk_overlap)
        for path in sorted(self.docs_dir.glob("*.rst")):
            lines = path.read_text(encoding="utf-8").splitlines()
            start = 0
            while start < len(lines):
                end = min(len(lines), start + self.chunk_lines)
                chunk_lines = lines[start:end]
                text = "\n".join(chunk_lines).strip()
                if text:
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "file": path.name,
                                "start_line": start + 1,
                                "end_line": end,
                                "source": str(path),
                            },
                        )
                    )
                if end == len(lines):
                    break
                start += step
        return docs


def render_doc(doc: Any) -> str:
    return (
        f"[Source: {doc.metadata['file']}:{doc.metadata['start_line']}-"
        f"{doc.metadata['end_line']}]\n{doc.page_content}"
    )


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


def normalize_batch(batch: Any) -> dict[str, list]:
    """RapidFire may provide either a dict-of-lists or a list of row dicts."""
    if isinstance(batch, dict):
        return batch
    if isinstance(batch, list):
        keys = sorted({key for row in batch for key in row})
        return {key: [row.get(key) for row in batch] for key in keys}
    if hasattr(batch, "to_dict"):
        return batch.to_dict()
    raise TypeError(f"Unsupported batch type: {type(batch)!r}")


def preprocess_batch(batch: dict[str, list], rag: Any, prompt_manager: Any) -> dict[str, list]:
    batch = normalize_batch(batch)
    all_docs = rag.get_context(batch_queries=batch["query"], serialize=False)
    serialized_context = rag.serialize_documents(all_docs)
    retrieved_spans = [
        [
            (
                str(doc.metadata["file"]),
                int(doc.metadata["start_line"]),
                int(doc.metadata["end_line"]),
            )
            for doc in docs
        ]
        for docs in all_docs
    ]

    prompts = [
        [
            {
                "role": "system",
                "content": (
                    "You answer questions about RapidFire AI documentation. "
                    "Use only the provided context. If the context is not enough, "
                    "say so briefly rather than guessing."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Retrieved context:\n{context}\n\n"
                    "Answer using only the retrieved context."
                ),
            },
        ]
        for question, context in zip(batch["query"], serialized_context)
    ]

    return {
        "prompts": prompts,
        "serialized_context": serialized_context,
        "retrieved_spans": retrieved_spans,
        **batch,
    }


def postprocess_batch(batch: dict[str, list]) -> dict[str, list]:
    return batch


def build_rag_spec(
    docs_dir: Path,
    spec: ExperimentConfig,
    RFLangChainRagSpec: Any,
) -> Any:
    _, HuggingFaceEmbeddings = require_langchain()

    if spec.use_reranker:
        # Over-retrieve, then let the cross-encoder pick the final FINAL_TOP_K.
        search_cfg = {"type": "similarity", "k": RERANKER_PRE_TOP_K}
        reranker_cfg = {
            "class": require_reranker_class(),
            "model_name": RERANKER_MODEL_NAME,
            "model_kwargs": {"device": "cpu"},
            "top_n": FINAL_TOP_K,
        }
    else:
        search_cfg = {"type": "similarity", "k": FINAL_TOP_K}
        reranker_cfg = None

    return RFLangChainRagSpec(
        document_loader=RSTChunkLoader(
            docs_dir=docs_dir,
            chunk_lines=spec.chunk_lines,
            chunk_overlap=spec.chunk_overlap,
        ),
        text_splitter=None,
        embedding_cfg={
            "class": HuggingFaceEmbeddings,
            "model_name": EMBEDDING_MODELS[spec.embedding_key],
            "model_kwargs": {"device": "cpu"},
            "encode_kwargs": {"normalize_embeddings": True, "batch_size": 32},
        },
        vector_store_cfg={"type": "faiss"},
        search_cfg=search_cfg,
        reranker_cfg=reranker_cfg,
        document_template=render_doc,
    )


def build_eval_configs(
    args: argparse.Namespace,
    RFGridSearch: Any,
    RFLangChainRagSpec: Any,
    RFOpenAIAPIModelConfig: Any,
) -> list[dict[str, Any]]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:  # pragma: no cover
        raise SystemExit(
            "OPENAI_API_KEY is required for RapidFire generation and judge evaluation.\n"
            "For TritonAI, export OPENAI_API_KEY from ~/api-key.txt and pass --base-url."
        )

    base_configs: list[dict[str, Any]] = []
    for spec in EXPERIMENT_CONFIGS:
        rag = build_rag_spec(
            docs_dir=Path(args.docs_dir),
            spec=spec,
            RFLangChainRagSpec=RFLangChainRagSpec,
        )
        openai_cfg = RFOpenAIAPIModelConfig(
            client_config={
                "api_key": api_key,
                "max_retries": 2,
                "base_url": TRITON_BASE_URL,
            },
            model_config={
                "model": args.generator_model,
                "temperature": 0.0,
                "max_completion_tokens": 256,
            },
            rpm_limit=args.rpm_limit,
            tpm_limit=args.tpm_limit,
            rag=rag,
            prompt_manager=None,
        )

        base_configs.append(
            {
                "pipeline": openai_cfg,
                "batch_size": args.batch_size,
                "preprocess_fn": preprocess_batch,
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

    # Run the configs through RFGridSearch so RapidFire can later expand any
    # nested List(...) hyperparameters and so the run_evals path matches the
    # idiomatic "config group" the project statement describes.
    grid = RFGridSearch(configs=base_configs)
    return grid.get_runs(seed=42)


def create_experiment(name: str, experiments_path: str, Experiment: Any) -> Any:
    # RapidFire versions have used both experiment_path and experiments_path in
    # examples. Prefer the installed public signature, then fall back for older
    # builds.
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


def summarize_results(results: dict[int, Any]) -> dict[str, Any]:
    serializable_runs = {}
    best_run = None
    best_score = float("-inf")

    for run_id, payload in results.items():
        batch_outputs, cumulative = payload
        metrics = cumulative if isinstance(cumulative, dict) else {}
        serializable_runs[str(run_id)] = {
            "metrics": metrics,
            "batch_output_keys": sorted(batch_outputs.keys())
            if isinstance(batch_outputs, dict)
            else [],
        }
        score = metrics.get("Generation Score (3 released)", {}).get("value")
        if score is None:
            score = metrics.get("Retrieval Score", {}).get("value", float("-inf"))
        if score > best_score:
            best_score = score
            best_run = {
                "run_id": run_id,
                "score": score,
                "metrics": metrics,
            }

    return {
        "best_run": best_run,
        "runs": serializable_runs,
    }


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()
    maybe_patch_datahub()
    if not os.getenv("JUDGE_BASE_URL"):
        os.environ["JUDGE_BASE_URL"] = TRITON_BASE_URL
    if not os.getenv("JUDGE_MODEL"):
        os.environ["JUDGE_MODEL"] = args.judge_model
    Experiment, RFGridSearch, RFLangChainRagSpec, RFOpenAIAPIModelConfig = require_rapidfire()
    api_key, key_source = resolve_triton_api_key(args)
    if not os.getenv("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = api_key

    validation_path = Path(args.validation)
    dataset = load_eval_dataset(validation_path)
    configs = build_eval_configs(args, RFGridSearch, RFLangChainRagSpec, RFOpenAIAPIModelConfig)

    print(f"Loaded {len(dataset)} validation examples.")
    print(f"Using TritonAI base URL: {TRITON_BASE_URL}")
    print(f"TritonAI key source: {key_source}")
    print(f"Generator model: {args.generator_model}")
    print(f"Judge model: {args.judge_model}")
    print(f"Prepared {len(configs)} RapidFire configs (RFGridSearch).")
    for spec in EXPERIMENT_CONFIGS:
        embedding = EMBEDDING_MODELS[spec.embedding_key]
        rerank_label = f"on(top_n={FINAL_TOP_K},pre_k={RERANKER_PRE_TOP_K})" if spec.use_reranker else "off"
        print(
            f"  {spec.name}: chunk_lines={spec.chunk_lines}, "
            f"overlap={spec.chunk_overlap}, embedding={embedding}, "
            f"reranker={rerank_label}, final_k={FINAL_TOP_K}"
        )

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
        seed=42,
    )

    summary = summarize_results(results)
    output_path = Path(args.results_json)
    ensure_parent(output_path)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    best = summary["best_run"]
    if best:
        print(
            f"Best run: {best['run_id']} "
            f"score={best['score']:.4f} "
            f"metrics={best['metrics']}"
        )
    print(f"Saved results summary to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
