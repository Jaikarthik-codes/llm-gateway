"""Small helpers that build 768-d unit vectors with a known cosine similarity."""

import math

from app.db.models import EMBEDDING_DIM


def unit(index: int) -> list[float]:
    """One-hot vector: unit(i) and unit(j) have similarity 0 when i != j."""
    vector = [0.0] * EMBEDDING_DIM
    vector[index] = 1.0
    return vector


def near(index: int, similarity: float) -> list[float]:
    """A unit vector whose cosine similarity with unit(index) is exactly `similarity`."""
    vector = [0.0] * EMBEDDING_DIM
    vector[index] = similarity
    vector[(index + 1) % EMBEDDING_DIM] = math.sqrt(1 - similarity**2)
    return vector
