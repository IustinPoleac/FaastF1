"""Finds the passages of the strategy library that fit a question.

The library holds a few dozen short passages, so plain word matching (TF-IDF) is enough. An earlier
version used a vector database for this: 100 MB of extra packages, some with known security holes.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer

from src.agent.documents import Document, all_static_documents

MIN_SIMILARITY = 0.05  # below this only common words match


class StrategyRetriever:
    def __init__(self, documents: list[Document]) -> None:
        self._texts = [d.text for d in documents]
        self._words = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self._matrix = self._words.fit_transform(self._texts)

    def query(self, question: str, n_results: int = 4) -> list[str]:
        """The best passages first; none when nothing in the library fits."""
        fit = (self._matrix @ self._words.transform([question]).T).toarray().ravel()
        best = fit.argsort()[::-1][:n_results]
        return [self._texts[i] for i in best if fit[i] >= MIN_SIMILARITY]


def build_retriever(extra: list[Document] | None = None) -> StrategyRetriever:
    """The library plus passages about the race on screen."""
    return StrategyRetriever([*all_static_documents(), *(extra or [])])
