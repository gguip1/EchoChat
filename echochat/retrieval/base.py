from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from echochat.turns import TurnPair


@dataclass(frozen=True)
class RetrievedExample:
    pair: TurnPair
    score: float


@dataclass(frozen=True)
class RetrievalResult:
    examples: list[RetrievedExample]
    confidence: str


class Retriever(Protocol):
    def retrieve(self, query: str, limit: int = 5) -> RetrievalResult:
        ...
