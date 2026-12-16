"""What a knowledge search returns for one question."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Passage:
    chunk_id: int | str
    text: str
    score: float
