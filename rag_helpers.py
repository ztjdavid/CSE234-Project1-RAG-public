"""Importable helpers for RapidFire RAG experiments.

Anything that is referenced from a RapidFire/Ray actor (and thus must be
picklable across processes) lives here rather than in run_experiments.py,
so that __module__ resolves to "rag_helpers" — a name workers can import —
instead of "__main__".
"""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class TopKRetriever(BaseRetriever):
    """LangChain retriever wrapper that truncates output to top-k.

    EnsembleRetriever returns the full RRF-merged list (up to the sum of its
    branches' top-k), so without this cap the hybrid grid cell would push
    more candidates downstream than the BM25 / dense cells, breaking
    apples-to-apples comparison across the main grid.
    """

    base_retriever: BaseRetriever
    top_k: int

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        return self.base_retriever.invoke(query)[: self.top_k]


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


def build_reranker_from_cfg(reranker_cfg: dict[str, Any]) -> Any:
    """Instantiate a CrossEncoderReranker from a config dict on the actor.

    Mirrors the lazy-build that RFLangChainRagSpec.build_pipeline() does
    internally, so we don't ship a heavy cross-encoder model from the driver.
    """
    cls = reranker_cfg["class"]
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder

    return cls(
        model=HuggingFaceCrossEncoder(
            model_name=reranker_cfg["model_name"],
            model_kwargs=reranker_cfg.get("model_kwargs", {}),
        ),
        top_n=reranker_cfg["top_n"],
    )


# Kept identical to the system message previously emitted via
# RFLangChainRagSpec → preprocess_batch. Pulled into a constant so the
# closure-based preprocess_fn produces byte-identical prompts to the original
# code path (modulo the chunk content, which is what we actually want to vary).
_SYSTEM_PROMPT = (
    "You answer questions about RapidFire AI documentation. "
    "Use only the provided context. If the context is not enough, "
    "say so briefly rather than guessing."
)


def make_preprocess_fn(
    retriever: BaseRetriever,
    reranker_cfg: dict[str, Any] | None,
    document_template: Callable[[Document], str],
) -> Callable[[Any, Any, Any], dict[str, list]]:
    """Build a preprocess_fn that runs retrieval+rerank using the given retriever
    instead of going through ``rag.get_context()``.

    Why: rapidfireai 0.15.2's controller deduplicates rag specs by
    ``LangChainRagSpec.get_hash()``, which does **not** include
    ``self.retriever``. When the only thing varying across configs is the
    retriever (no embedding_cfg / vector_store_cfg / text_splitter), all hashes
    collide and only the first config's retriever is actually used at retrieval
    time. We sidestep that by ignoring the rag arg entirely and invoking our
    own retriever directly inside preprocess_fn.

    The returned closure is dill-picklable for Ray actors because this factory
    lives in ``rag_helpers`` (not ``__main__``).
    """
    # Cell-mutated holder so the heavy reranker is built once per actor
    # process on first call, not on every batch.
    _state: dict[str, Any] = {"reranker": None, "built": False}

    def preprocess_fn(batch: Any, rag: Any, prompt_manager: Any) -> dict[str, list]:
        b = normalize_batch(batch)
        queries = b["query"]
        batch_docs: list[list[Document]] = retriever.batch(queries)

        if reranker_cfg is not None:
            if not _state["built"]:
                _state["reranker"] = build_reranker_from_cfg(reranker_cfg)
                _state["built"] = True
            reranker = _state["reranker"]
            batch_docs = [
                reranker.compress_documents(docs, q)
                for q, docs in zip(queries, batch_docs)
            ]

        serialized_context = [
            "\n\n".join(document_template(d) for d in docs) for docs in batch_docs
        ]
        retrieved_spans = [
            [
                (
                    str(d.metadata["file"]),
                    int(d.metadata["start_line"]),
                    int(d.metadata["end_line"]),
                )
                for d in docs
            ]
            for docs in batch_docs
        ]

        prompts = [
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{q}\n\n"
                        f"Retrieved context:\n{ctx}\n\n"
                        "Answer using only the retrieved context."
                    ),
                },
            ]
            for q, ctx in zip(queries, serialized_context)
        ]

        return {
            "prompts": prompts,
            "serialized_context": serialized_context,
            "retrieved_spans": retrieved_spans,
            **b,
        }

    return preprocess_fn


def render_doc(doc: Document) -> str:
    """Default per-document template used in prompts.

    Pulled into rag_helpers so closures that capture it carry a
    rag_helpers-rooted reference (not __main__).
    """
    return (
        f"[Source: {doc.metadata['file']}:{doc.metadata['start_line']}-"
        f"{doc.metadata['end_line']}]\n{doc.page_content}"
    )
