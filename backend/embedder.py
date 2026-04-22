"""
embedder.py – Thin wrapper around sentence-transformers.

Loads the model once at import time and exposes helpers for single and
batch embedding.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Union

from sentence_transformers import SentenceTransformer

from .config import cfg


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """Load and cache the embedding model (first call may take a few seconds)."""
    return SentenceTransformer(cfg.EMBEDDING_MODEL)


def embed_text(text: str) -> list[float]:
    """Embed a single string and return a list of floats."""
    model = _load_model()
    vec = model.encode(text, normalize_embeddings=True)
    return vec.tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of strings, returning a list of vectors."""
    if not texts:
        return []
    model = _load_model()
    vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return [v.tolist() for v in vecs]


def entity_to_text(entity: dict) -> str:
    """
    Convert a code entity dict to a searchable text string.
    Combines name, kind, file, docstring, and a snippet of source.
    """
    parts = [
        f"{entity['kind']}: {entity['name']}",
        f"file: {entity['file']}",
    ]
    if entity.get("docstring"):
        parts.append(f"docstring: {entity['docstring']}")
    if entity.get("args"):
        parts.append(f"args: {', '.join(entity['args'])}")
    if entity.get("bases"):
        parts.append(f"inherits: {', '.join(entity['bases'])}")
    if entity.get("calls"):
        parts.append(f"calls: {', '.join(entity['calls'][:10])}")
    if entity.get("source"):
        parts.append(entity["source"][:500])
    return "\n".join(parts)
