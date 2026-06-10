"""
ChromaDB vector store for F1 strategy RAG.

The collection is built on first use from the static regulation/strategy
documents and any race summaries passed at initialisation. It persists to
disk so subsequent runs skip the embedding step.

Usage:
    retriever = StrategyRetriever()
    retriever.add_documents(documents)
    results = retriever.query("Should I undercut now?", n_results=3)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.agent.documents import Document

log = logging.getLogger(__name__)

CHROMA_PATH = str(Path(__file__).parent.parent.parent / "chroma_db")
COLLECTION_NAME = "f1_strategy"


class StrategyRetriever:
    def __init__(self) -> None:
        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=CHROMA_PATH)
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            log.info(
                "ChromaDB loaded — collection '%s' has %d documents",
                COLLECTION_NAME,
                self._collection.count(),
            )
            self._available = True
        except ImportError:
            log.warning(
                "chromadb not installed. Install with: pip install chromadb\n"
                "RAG retrieval will be disabled; the agent will answer from its context only."
            )
            self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def add_documents(self, documents: list["Document"], skip_existing: bool = True) -> int:
        """Add documents to the collection. Returns number of new documents added."""
        if not self._available:
            return 0

        if skip_existing:
            existing_ids = set(self._collection.get(include=[])["ids"])
            documents = [d for d in documents if d.id not in existing_ids]

        if not documents:
            return 0

        self._collection.add(
            ids=[d.id for d in documents],
            documents=[d.text for d in documents],
            metadatas=[d.metadata for d in documents],
        )
        log.info("Added %d documents to ChromaDB", len(documents))
        return len(documents)

    def query(self, query_text: str, n_results: int = 4) -> list[str]:
        """Return top-n most relevant document texts for a query."""
        if not self._available or self._collection.count() == 0:
            return []

        results = self._collection.query(
            query_texts=[query_text],
            n_results=min(n_results, self._collection.count()),
            include=["documents", "distances"],
        )
        docs = results.get("documents", [[]])[0]
        distances = results.get("distances", [[]])[0]

        # Only return documents with cosine distance < 0.8 (reasonably relevant)
        filtered = [doc for doc, dist in zip(docs, distances) if dist < 0.8]
        return filtered

    def reset(self) -> None:
        """Delete and recreate the collection. Use to force a full rebuild."""
        if not self._available:
            return
        import chromadb
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        log.info("ChromaDB collection reset")

    def document_count(self) -> int:
        return self._collection.count() if self._available else 0


def build_retriever(extra_documents: list["Document"] | None = None) -> StrategyRetriever:
    """Initialise retriever, seed with static docs, and optionally add race summaries."""
    from src.agent.documents import all_static_documents

    retriever = StrategyRetriever()
    if not retriever.available:
        return retriever

    # Always try to add static docs (skip_existing means this is idempotent)
    retriever.add_documents(all_static_documents())

    if extra_documents:
        retriever.add_documents(extra_documents)

    return retriever
