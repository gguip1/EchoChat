from __future__ import annotations

from collections import Counter
from math import log, sqrt

from echochat.retrieval.base import RetrievedExample, RetrievalResult
from echochat.turns import TurnPair


class TfidfRetriever:
    def __init__(self, pairs: list[TurnPair]):
        self.pairs = pairs
        self._documents = [_term_counts(pair.me_text) for pair in pairs]
        self._idf = _inverse_document_frequency(self._documents)
        self._vectors = [_tfidf_vector(document, self._idf) for document in self._documents]

    def retrieve(self, query: str, limit: int = 5) -> RetrievalResult:
        if not self.pairs or not query.strip() or not self._vectors:
            return RetrievalResult(examples=[], confidence="low")

        query_vector = _tfidf_vector(_term_counts(query), self._idf)
        ranked = sorted(
            ((index, _cosine_similarity(query_vector, vector)) for index, vector in enumerate(self._vectors)),
            key=lambda item: item[1],
            reverse=True,
        )
        best_score = ranked[0][1] if ranked else 0.0

        if best_score < 0.08:
            return RetrievalResult(examples=[], confidence="low")

        confidence = "high" if best_score >= 0.35 else "medium"
        max_examples = limit if confidence == "high" else min(limit, 3)
        examples = [
            RetrievedExample(pair=self.pairs[index], score=float(score))
            for index, score in ranked
            if score > 0
        ][:max_examples]
        return RetrievalResult(examples=examples, confidence=confidence)


def _term_counts(text: str) -> Counter[str]:
    normalized = f" {text.strip().lower()} "
    terms: list[str] = []
    for size in range(2, 5):
        terms.extend(normalized[index : index + size] for index in range(0, max(0, len(normalized) - size + 1)))
    return Counter(term for term in terms if term.strip())


def _inverse_document_frequency(documents: list[Counter[str]]) -> dict[str, float]:
    if not documents:
        return {}

    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(document.keys())

    total = len(documents)
    return {term: log((1 + total) / (1 + frequency)) + 1 for term, frequency in document_frequency.items()}


def _tfidf_vector(term_counts: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    total_terms = sum(term_counts.values())
    if total_terms == 0:
        return {}
    return {
        term: (count / total_terms) * idf.get(term, 0.0)
        for term, count in term_counts.items()
        if idf.get(term, 0.0) > 0
    }


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0

    shared = set(left) & set(right)
    numerator = sum(left[term] * right[term] for term in shared)
    left_norm = sqrt(sum(value * value for value in left.values()))
    right_norm = sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)
