"""
rag_engine.py – ChromaDB-backed vector store for code entity retrieval.

Responsibilities
────────────────
- Persist entity embeddings in a ChromaDB collection.
- Accept a natural-language query string and return the top-k most similar
  code entities together with their distance scores.
- Support clearing / re-indexing the collection.
"""

from __future__ import annotations

import os
from typing import Any

import chromadb
from chromadb.config import Settings

from .config import cfg
from .embedder import embed_text, embed_batch, entity_to_text


class RAGEngine:
    def __init__(self) -> None:
        os.makedirs(cfg.CHROMA_DB_PATH, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=cfg.CHROMA_DB_PATH,
        )
        self._collection = self._client.get_or_create_collection(
            name=cfg.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    # ── public API ────────────────────────────────────────────────────────────

    @property
    def count(self) -> int:
        return self._collection.count()

    def index_entities(self, entities: list[dict[str, Any]]) -> None:
        """
        Embed all entities and upsert into ChromaDB.
        Called after parsing; safe to call multiple times (upserts by id).
        """
        if not entities:
            return

        ids       = [e["id"] for e in entities]
        texts     = [entity_to_text(e) for e in entities]
        embeddings = embed_batch(texts)

        # ChromaDB metadatas must be flat dicts with str/int/float/bool values
        metadatas = [
            {
                "kind":       e.get("kind", ""),
                "name":       e.get("name", ""),
                "file":       e.get("file", ""),
                "line_start": e.get("line_start", 0),
                "line_end":   e.get("line_end", 0),
                "docstring":  (e.get("docstring") or "")[:500],
                "source":     (e.get("source") or "")[:1000],
                "calls":      ", ".join(e.get("calls", [])[:20]),
                "args":       ", ".join(e.get("args", [])),
                "bases":      ", ".join(e.get("bases", [])),
            }
            for e in entities
        ]

        # Upsert in batches of 500 (ChromaDB recommendation)
        batch = 500
        for i in range(0, len(ids), batch):
            self._collection.upsert(
                ids=ids[i:i+batch],
                embeddings=embeddings[i:i+batch],
                documents=texts[i:i+batch],
                metadatas=metadatas[i:i+batch],
            )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Embed the query and return the top-k most similar entities.

        Returns a list of dicts, each containing:
            id, score, kind, name, file, line_start, line_end,
            docstring, source, calls, args, bases
        """
        k = top_k or cfg.RETRIEVAL_TOP_K
        if self._collection.count() == 0:
            return []

        q_vec = embed_text(query)
        results = self._collection.query(
            query_embeddings=[q_vec],
            n_results=min(k, self._collection.count()),
            include=["metadatas", "distances", "documents"],
        )

        hits: list[dict[str, Any]] = []
        for idx, (doc_id, meta, dist) in enumerate(zip(
            results["ids"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            hits.append({
                "id":         doc_id,
                "score":      round(1 - dist, 4),   # cosine similarity
                "kind":       meta.get("kind", ""),
                "name":       meta.get("name", ""),
                "file":       meta.get("file", ""),
                "line_start": meta.get("line_start", 0),
                "line_end":   meta.get("line_end", 0),
                "docstring":  meta.get("docstring", ""),
                "source":     meta.get("source", ""),
                "calls":      [c.strip() for c in meta.get("calls", "").split(",") if c.strip()],
                "args":       [a.strip() for a in meta.get("args", "").split(",") if a.strip()],
                "bases":      [b.strip() for b in meta.get("bases", "").split(",") if b.strip()],
            })

        return hits

    def clear(self) -> None:
        """Delete and recreate the collection (full re-index)."""
        self._client.delete_collection(cfg.CHROMA_COLLECTION)
        self._collection = self._client.get_or_create_collection(
            name=cfg.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )


# ── module-level singleton ────────────────────────────────────────────────────
rag = RAGEngine()
