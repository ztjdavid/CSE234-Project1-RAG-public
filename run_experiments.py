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
# inherit env vars. Push ROOT (for rag_helpers.TopKRetriever, used by the
# hybrid retriever) and METRICS_DIR (for project1_eval imports inside
# Metrics/rapidfire_integration_example.py) onto PYTHONPATH so they resolve
# inside worker processes.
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
        "--cpus-per-actor",
        type=float,
        default=2.0,
        help=(
            "CPUs reserved per Ray actor. Must satisfy "
            "num_actors * cpus_per_actor <= total Ray CPUs (8 on Datahub), "
            "otherwise actors never schedule."
        ),
    )
    parser.add_argument(
        "--gpus-per-actor",
        type=float,
        default=0.0,
        help="GPUs per actor; default 0 since Datahub instances are CPU-only.",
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


def require_retriever_libs():
    """Resolve LangChain retriever classes used by the experiment grid.

    BM25Retriever lives in langchain_community; EnsembleRetriever is only
    exposed via langchain_classic in the installed version.
    """
    try:
        from langchain_community.retrievers import BM25Retriever
        from langchain_community.vectorstores import FAISS
        from langchain_classic.retrievers import EnsembleRetriever
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "Required LangChain retriever modules are missing "
            "(BM25Retriever, EnsembleRetriever, FAISS)."
        ) from exc
    return BM25Retriever, EnsembleRetriever, FAISS


# TopKRetriever lives in a sibling module so that __module__ resolves to a
# name Ray actors can import. When run_experiments.py is executed as a
# script, classes defined here would have __module__ == "__main__", which
# the dill pickler in worker processes cannot locate. The closure returned by
# make_preprocess_fn has the same constraint, so it lives next to it.
from rag_helpers import (
    ExpandedQueryRetriever,
    TopKRetriever,
    make_main_bm25_reranker_preprocess_fn,
    make_preprocess_fn,
    render_doc,
)

# Reuse main.py's section-aware RST chunker so the experiment grid and the
# deterministic main pipeline see identical chunk boundaries.
from main import build_rst_chunks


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


DENSE_EMBEDDING_MODELS: dict[str, str] = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge":    "BAAI/bge-small-en-v1.5",
}

# The hybrid retriever fuses BM25 with one dense retriever via RRF; we hold the
# dense side at MiniLM so the hybrid cell is a clean superset of the BM25 and
# Dense-MiniLM cells (no extra confounding embedding choice).
HYBRID_DENSE_KEY = "minilm"

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

# Chunking is held constant in the main grid (varied separately in the
# Clone-Modify ablation). We reuse main.py's section-aware RST chunker:
# short sections (<= MAX_SECTION_TOKENS) stay whole so each topical unit
# travels together; longer sections are paragraph-packed into chunks of
# ~TARGET_CHUNK_TOKENS. Per-chunk metadata still records (file, start_line,
# end_line) so retrieved spans map directly to the project scoring format.
TARGET_CHUNK_TOKENS = 300
MAX_SECTION_TOKENS = 700

# Final number of chunks non-reranker configs retrieve. Reranker configs
# over-retrieve and then keep only RERANKER_TOP_N chunks for this ablation.
# The BM25+reranker parity config bypasses the generic path and uses
# main.py's TOP_K_RETRIEVAL/TOP_K_SOURCES inside its preprocess_fn.
FINAL_TOP_K = 5
RERANKER_TOP_N = 1
RERANKER_PRE_TOP_K = 30

RETRIEVER_KINDS = ("bm25", "dense_minilm", "dense_bge", "hybrid")


@dataclass(frozen=True)
class ExperimentConfig:
    """One cell in the retriever x reranker grid.

    The main grid varies retrieval strategy and reranking — the two knobs we
    expect to dominate retrieval and downstream generation metrics. Chunking,
    final top-k, and prompt are held constant; ablations on those are run
    separately as Clone-Modify steps on the winning config.
    """

    name: str
    retriever_kind: str   # one of RETRIEVER_KINDS
    use_reranker: bool


# 4 retrievers x 2 reranker on/off = 8 configs, matching the PDF requirement
# of "at least 8 meaningfully distinct configs". The retriever axis spans
# sparse (BM25), two dense embedding models (MiniLM, BGE), and a sparse+dense
# hybrid via RRF — covering the families the PDF explicitly calls out.
def _build_experiment_configs() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    for kind in RETRIEVER_KINDS:
        for use_reranker in (False, True):
            rerank_tag = "rerank" if use_reranker else "norerank"
            configs.append(
                ExperimentConfig(
                    name=f"{kind}-{rerank_tag}",
                    retriever_kind=kind,
                    use_reranker=use_reranker,
                )
            )
    return configs


EXPERIMENT_CONFIGS: list[ExperimentConfig] = _build_experiment_configs()


class RSTChunkLoader:
    """LangChain-compatible loader that emits pre-chunked RST documents.

    Delegates chunking to main.build_rst_chunks so the experiment grid sees
    the exact same section/paragraph boundaries as the deterministic main.py
    pipeline. The resulting Documents carry (file, start_line, end_line)
    metadata, matching the project scoring format
    {"file": ..., "lines": [start, end]}.
    """

    def __init__(
        self,
        docs_dir: str | Path,
        target_chunk_tokens: int = TARGET_CHUNK_TOKENS,
        max_section_tokens: int = MAX_SECTION_TOKENS,
    ):
        self.docs_dir = Path(docs_dir)
        self.target_chunk_tokens = target_chunk_tokens
        self.max_section_tokens = max_section_tokens

    def load(self) -> list:
        Document, _ = require_langchain()
        chunks = build_rst_chunks(
            self.docs_dir,
            target_chunk_tokens=self.target_chunk_tokens,
            max_section_tokens=self.max_section_tokens,
        )
        return [
            Document(
                page_content=f"{chunk.file} {chunk.heading}\n{chunk.text}",
                metadata={
                    "file": chunk.file,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "source": str(self.docs_dir / chunk.file),
                    "heading": chunk.heading,
                    "context_text": chunk.text,
                },
            )
            for chunk in chunks
        ]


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


def _build_dense_retriever(
    documents: list[Any],
    embedding_model: str,
    k: int,
) -> Any:
    _, HuggingFaceEmbeddings = require_langchain()
    _, _, FAISS = require_retriever_libs()
    embedding = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
    vector_store = FAISS.from_documents(documents, embedding)
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})


def build_retriever(
    documents: list[Any],
    retriever_kind: str,
    k: int,
) -> Any:
    """Construct a LangChain BaseRetriever for the requested family.

    All retrievers operate on the same chunked documents so the only knob
    actually varying across the main grid is retrieval strategy.
    """
    BM25Retriever, EnsembleRetriever, _ = require_retriever_libs()

    if retriever_kind == "bm25":
        bm25 = BM25Retriever.from_documents(documents, k=k)
        return ExpandedQueryRetriever(base_retriever=bm25)

    if retriever_kind == "dense_minilm":
        return _build_dense_retriever(documents, DENSE_EMBEDDING_MODELS["minilm"], k)

    if retriever_kind == "dense_bge":
        return _build_dense_retriever(documents, DENSE_EMBEDDING_MODELS["bge"], k)

    if retriever_kind == "hybrid":
        bm25 = ExpandedQueryRetriever(
            base_retriever=BM25Retriever.from_documents(documents, k=k)
        )
        dense = _build_dense_retriever(
            documents, DENSE_EMBEDDING_MODELS[HYBRID_DENSE_KEY], k
        )
        # Equal-weight RRF over BM25 and dense top-k each. The merged list
        # can exceed k unique docs, so we cap to k for parity with the
        # non-hybrid cells in the same grid.
        ensemble = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.5, 0.5])
        return TopKRetriever(base_retriever=ensemble, top_k=k)

    raise ValueError(f"Unknown retriever_kind: {retriever_kind!r}")


def build_rag_spec(
    docs_dir: Path,
    spec: ExperimentConfig,
    RFLangChainRagSpec: Any,
) -> tuple[Any, Any, dict[str, Any] | None]:
    """Build the rag spec plus the standalone retriever / reranker_cfg.

    The retriever and reranker_cfg are returned alongside the wrapped
    RFLangChainRagSpec because preprocess_fn now invokes them directly,
    bypassing rag.get_context(). See rag_helpers.make_preprocess_fn for the
    rationale (rapidfireai 0.15.2's get_hash() ignores self.retriever and
    causes context-cache collisions across configs that vary only by
    retriever).
    """
    # Chunking is held constant for the main grid; load once per config so the
    # retriever owns its own document copy (Ray ships pickled retrievers to
    # actors, so we cannot share document objects across configs anyway).
    documents = RSTChunkLoader(
        docs_dir=docs_dir,
        target_chunk_tokens=TARGET_CHUNK_TOKENS,
        max_section_tokens=MAX_SECTION_TOKENS,
    ).load()

    pre_k = RERANKER_PRE_TOP_K if spec.use_reranker else FINAL_TOP_K
    retriever = build_retriever(documents, spec.retriever_kind, k=pre_k)

    if spec.use_reranker:
        reranker_cfg = {
            "class": require_reranker_class(),
            "model_name": RERANKER_MODEL_NAME,
            "model_kwargs": {"device": "cpu"},
            "top_n": RERANKER_TOP_N,
        }
    else:
        reranker_cfg = None

    # The rag spec is still constructed and threaded into RFOpenAIAPIModelConfig
    # to keep RapidFire's controller wiring happy, but its retriever / reranker
    # are not what actually runs at retrieval time — see make_preprocess_fn.
    rag = RFLangChainRagSpec(
        retriever=retriever,
        reranker_cfg=reranker_cfg,
        document_template=render_doc,
    )
    return rag, retriever, reranker_cfg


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
    rag_hash_log: list[tuple[str, str]] = []
    for spec in EXPERIMENT_CONFIGS:
        rag, retriever, reranker_cfg = build_rag_spec(
            docs_dir=Path(args.docs_dir),
            spec=spec,
            RFLangChainRagSpec=RFLangChainRagSpec,
        )
        # Diagnostic: log get_hash() plus the per-config retriever type so we
        # can verify (a) the upstream rapidfireai bug — get_hash() ignores
        # self.retriever and yields one hash for all 8 configs — is still
        # present, and (b) we are working around it by using a per-config
        # preprocess_fn. experiment_name is injected later by the controller,
        # so get_hash() here uses "unknown" — that does not affect collision
        # detection: if 8 hashes match before injection, they still match
        # after.
        rag_hash = rag.get_hash()
        rag_hash_log.append((spec.name, rag_hash))
        print(
            f"[diag] {spec.name}: hash={rag_hash[:12]} "
            f"retriever={type(retriever).__name__} "
            f"reranker_cfg={'on' if reranker_cfg else 'off'}"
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
                "max_completion_tokens": 600,
            },
            rpm_limit=args.rpm_limit,
            tpm_limit=args.tpm_limit,
            rag=rag,
            prompt_manager=None,
        )

        # Per-config preprocess_fn closes over THIS config's retriever +
        # reranker_cfg, so the controller's hash-based context dedup cannot
        # silently drop the retriever. For the report's headline BM25+reranker
        # config, use the same retrieval/context/source path as main.py so the
        # RapidFire run and the deterministic submission entrypoint are directly
        # comparable.
        if spec.retriever_kind == "bm25" and spec.use_reranker:
            preprocess_fn = make_main_bm25_reranker_preprocess_fn(args.docs_dir)
        else:
            preprocess_fn = make_preprocess_fn(
                retriever=retriever,
                reranker_cfg=reranker_cfg,
                document_template=render_doc,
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

    # Diagnostic summary: hashes still collide (we did not patch
    # rapidfireai itself), but the per-config preprocess_fn now invokes its
    # own retriever directly, so controller cache dedup no longer silently
    # forces every run to share one retriever's output.
    unique_hashes = {h for _, h in rag_hash_log}
    print(
        f"[diag] {len(rag_hash_log)} rag specs produced "
        f"{len(unique_hashes)} unique hash(es) — preprocess_fn bypass active."
    )
    if len(unique_hashes) > 1:
        for name, h in rag_hash_log:
            print(f"[diag]   {name} -> {h[:12]}")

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
    print(
        f"  Held-constant: target_chunk_tokens={TARGET_CHUNK_TOKENS}, "
        f"max_section_tokens={MAX_SECTION_TOKENS}, final_k={FINAL_TOP_K}"
    )
    for spec in EXPERIMENT_CONFIGS:
        rerank_label = (
            f"on(top_n={RERANKER_TOP_N},pre_k={RERANKER_PRE_TOP_K})"
            if spec.use_reranker
            else "off"
        )
        note = " (main.py parity preprocess)" if spec.retriever_kind == "bm25" and spec.use_reranker else ""
        print(f"  {spec.name}: retriever={spec.retriever_kind}, reranker={rerank_label}{note}")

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
