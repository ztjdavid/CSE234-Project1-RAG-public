"""Importable helpers for RapidFire RAG experiments.

Anything that is referenced from a RapidFire/Ray actor (and thus must be
picklable across processes) lives here rather than in run_experiments.py,
so that __module__ resolves to "rag_helpers" — a name workers can import —
instead of "__main__".
"""

from __future__ import annotations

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
