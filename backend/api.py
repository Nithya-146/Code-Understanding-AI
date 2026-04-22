"""
api.py – FastAPI application exposing all backend capabilities over HTTP.

Endpoints
─────────
POST /api/index             Index a directory (streaming SSE progress)
GET  /api/index/stream      SSE stream for live indexing progress
POST /api/query             Natural-language query
GET  /api/graph             Full knowledge graph JSON
GET  /api/subgraph/{node}   1-hop subgraph around a node
GET  /api/status            System health & stats
GET  /                      Serve the frontend SPA
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .ast_parser  import parse_directory
from .kg_builder  import kg
from .rag_engine  import rag
from .query_handler import answer_query
from . import llm_engine
from .config import cfg

# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Code Understanding System", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── shared state ──────────────────────────────────────────────────────────────
_index_state: dict[str, Any] = {
    "indexed":      False,
    "path":         None,
    "entity_count": 0,
    "node_count":   0,
    "edge_count":   0,
    "indexed_at":   None,
    "indexing":     False,     # True while an index job is in progress
}

# SSE progress queue (simple in-process broadcast)
_sse_queues: list[asyncio.Queue] = []


def _broadcast(msg: dict) -> None:
    """Push a progress event to all connected SSE clients."""
    data = json.dumps(msg)
    for q in _sse_queues:
        try:
            q.put_nowait(data)
        except asyncio.QueueFull:
            pass


# ── request / response models ─────────────────────────────────────────────────

class IndexRequest(BaseModel):
    path: str

class QueryRequest(BaseModel):
    query: str
    top_k: int = cfg.RETRIEVAL_TOP_K


# ─────────────────────────────────────────────────────────────────────────────
# /api/index  –  index with SSE progress
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/index")
async def index_codebase(req: IndexRequest):
    """Parse a directory, build the KG, and populate ChromaDB."""
    path = Path(req.path).resolve()
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"Path does not exist: {path}")
    if not path.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a directory: {path}")
    if _index_state["indexing"]:
        raise HTTPException(status_code=409, detail="Indexing already in progress.")

    _index_state["indexing"] = True
    try:
        # ── Step 1: Parse ─────────────────────────────────────────────────────
        _broadcast({"step": 1, "total": 4, "msg": "Discovering & parsing Python files…", "pct": 10})
        entities = await asyncio.to_thread(parse_directory, path)

        if not entities:
            _broadcast({"step": 0, "total": 4, "msg": "No Python files found.", "pct": 0, "error": True})
            return JSONResponse({"status": "warning", "message": "No Python files found."})

        _broadcast({"step": 1, "total": 4, "msg": f"Parsed {len(entities)} entities.", "pct": 30})

        # ── Step 2: Build KG ──────────────────────────────────────────────────
        _broadcast({"step": 2, "total": 4, "msg": "Building knowledge graph…", "pct": 45})
        await asyncio.to_thread(kg.build, entities)
        await asyncio.to_thread(kg.save)
        _broadcast({"step": 2, "total": 4,
                    "msg": f"Graph: {kg.G.number_of_nodes()} nodes, {kg.G.number_of_edges()} edges.",
                    "pct": 60})

        # ── Step 3: Embed + store ─────────────────────────────────────────────
        _broadcast({"step": 3, "total": 4, "msg": "Generating embeddings…", "pct": 65})
        await asyncio.to_thread(rag.clear)
        _broadcast({"step": 3, "total": 4, "msg": "Storing in vector database…", "pct": 80})
        await asyncio.to_thread(rag.index_entities, entities)
        _broadcast({"step": 3, "total": 4, "msg": f"Indexed {rag.count} vectors.", "pct": 92})

        # ── Step 4: Done ──────────────────────────────────────────────────────
        _index_state.update({
            "indexed":      True,
            "path":         str(path),
            "entity_count": len(entities),
            "node_count":   kg.G.number_of_nodes(),
            "edge_count":   kg.G.number_of_edges(),
            "indexed_at":   time.strftime("%Y-%m-%d %H:%M:%S"),
            "indexing":     False,
        })
        payload = {
            "status":       "ok",
            "path":         str(path),
            "entity_count": len(entities),
            "node_count":   kg.G.number_of_nodes(),
            "edge_count":   kg.G.number_of_edges(),
        }
        _broadcast({"step": 4, "total": 4, "msg": "Indexing complete! ✅", "pct": 100, **payload})
        return payload

    except Exception as e:
        _index_state["indexing"] = False
        _broadcast({"step": 0, "total": 4, "msg": str(e), "pct": 0, "error": True})
        raise HTTPException(status_code=500, detail=str(e))


# ── SSE progress stream ───────────────────────────────────────────────────────

@app.get("/api/index/stream")
async def index_stream():
    """Server-Sent Events stream for live indexing progress."""
    q: asyncio.Queue = asyncio.Queue(maxsize=32)
    _sse_queues.append(q)

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            while True:
                try:
                    data = await asyncio.wait_for(q.get(), timeout=25)
                    yield f"data: {data}\n\n"
                    if json.loads(data).get("pct") == 100 or json.loads(data).get("error"):
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"   # prevent proxy timeout
        finally:
            _sse_queues.remove(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# /api/query
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/query")
async def query_codebase(req: QueryRequest):
    """Run a natural-language query over the indexed codebase."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        result = await asyncio.to_thread(answer_query, req.query, req.top_k)
        return {
            "query":    result.query,
            "answer":   result.answer,
            "llm_used": result.llm_used,
            "evidence": [
                {
                    "entity_id":  e.entity_id,
                    "name":       e.name,
                    "kind":       e.kind,
                    "file":       e.file,
                    "line_start": e.line_start,
                    "line_end":   e.line_end,
                    "score":      e.score,
                    "snippet":    e.snippet,
                    "relations":  e.relations,
                }
                for e in result.evidence
            ],
            "subgraph": result.subgraph,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────────────────────
# /api/graph  &  /api/subgraph
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/graph")
async def get_full_graph():
    """Return the complete knowledge graph as JSON."""
    graph_path = cfg.GRAPH_JSON_PATH
    if not os.path.exists(graph_path):
        return {"nodes": [], "edges": []}
    with open(graph_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/subgraph/{node_id:path}")
async def get_subgraph(node_id: str):
    """Return 1-hop neighbourhood of a specific node."""
    data = kg.neighbours(node_id, depth=1)
    if not data["nodes"]:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found.")
    return data


# ─────────────────────────────────────────────────────────────────────────────
# /api/status
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/status")
async def get_status():
    """Health check and index statistics."""
    return {
        "status":          "ok",
        "llm":             llm_engine.provider_info(),
        "llm_available":   llm_engine.is_available(),
        "embedding_model": cfg.EMBEDDING_MODEL,
        "vector_count":    rag.count,
        **_index_state,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Serve the frontend SPA (must come AFTER all /api/* routes)
# ─────────────────────────────────────────────────────────────────────────────
_frontend = Path(__file__).resolve().parent.parent / "frontend"

if _frontend.exists():
    app.mount("/static", StaticFiles(directory=str(_frontend)), name="static")

    @app.get("/")
    async def serve_index():
        return FileResponse(str(_frontend / "index.html"))

    @app.get("/{catch_all:path}")
    async def serve_spa(catch_all: str):
        """Fall-through for SPA routes."""
        f = _frontend / catch_all
        if f.exists() and f.is_file():
            return FileResponse(str(f))
        return FileResponse(str(_frontend / "index.html"))
