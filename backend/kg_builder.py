"""
kg_builder.py – Builds a directed knowledge graph from parsed code entities.

Graph schema
────────────
Nodes
  id    : entity id (e.g. "backend/ast_parser.py::CodeParser")
  kind  : module | class | function
  name  : short name
  file  : relative source path

Edges
  calls     : function → function  (function body calls another)
  imports   : module   → module
  inherits  : class    → class
  defined_in: function/class → module
  method_of : function → class
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import networkx as nx

from .config import cfg


class KnowledgeGraphBuilder:
    def __init__(self) -> None:
        self.G: nx.DiGraph = nx.DiGraph()
        self._entity_index: dict[str, dict] = {}   # id → entity

    # ── public API ────────────────────────────────────────────────────────────

    def build(self, entities: list[dict[str, Any]]) -> nx.DiGraph:
        """
        Given a flat list of code entities (from ast_parser), build and
        return a directed knowledge graph.
        """
        self.G.clear()
        self._entity_index = {e["id"]: e for e in entities}

        # Pass 1 – add all nodes
        for e in entities:
            self.G.add_node(
                e["id"],
                kind=e["kind"],
                name=e["name"],
                file=e["file"],
                line_start=e.get("line_start", 0),
                line_end=e.get("line_end", 0),
                docstring=e.get("docstring", "")[:300],
            )

        # Pass 2 – add edges
        for e in entities:
            self._add_edges(e)

        return self.G

    def save(self, path: str | None = None) -> None:
        """Serialise the graph to JSON for the frontend."""
        out = path or cfg.GRAPH_JSON_PATH
        os.makedirs(os.path.dirname(out), exist_ok=True)

        data = {
            "nodes": [
                {"id": n, **self.G.nodes[n]}
                for n in self.G.nodes
            ],
            "edges": [
                {"source": u, "target": v, "relation": d.get("relation", "")}
                for u, v, d in self.G.edges(data=True)
            ],
        }
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def neighbours(self, node_id: str, depth: int = 1) -> dict[str, Any]:
        """Return nodes and edges within `depth` hops of `node_id`."""
        if node_id not in self.G:
            return {"nodes": [], "edges": []}

        visited: set[str] = {node_id}
        frontier = {node_id}
        for _ in range(depth):
            next_frontier: set[str] = set()
            for n in frontier:
                next_frontier |= set(self.G.successors(n))
                next_frontier |= set(self.G.predecessors(n))
            frontier = next_frontier - visited
            visited |= next_frontier

        sub = self.G.subgraph(visited)
        return {
            "nodes": [{"id": n, **sub.nodes[n]} for n in sub.nodes],
            "edges": [
                {"source": u, "target": v, "relation": d.get("relation", "")}
                for u, v, d in sub.edges(data=True)
            ],
        }

    def node_relations(self, node_id: str) -> list[dict[str, str]]:
        """Return human-readable relation strings for a node (for LLM context)."""
        if node_id not in self.G:
            return []
        relations = []
        for _, tgt, data in self.G.out_edges(node_id, data=True):
            tgt_name = self.G.nodes[tgt].get("name", tgt)
            relations.append({
                "relation": data.get("relation", "related_to"),
                "target":   tgt_name,
                "target_id": tgt,
                "target_kind": self.G.nodes[tgt].get("kind", ""),
            })
        for src, _, data in self.G.in_edges(node_id, data=True):
            src_name = self.G.nodes[src].get("name", src)
            relations.append({
                "relation": f"<-{data.get('relation', 'related_to')}",
                "target":   src_name,
                "target_id": src,
                "target_kind": self.G.nodes[src].get("kind", ""),
            })
        return relations

    # ── internals ─────────────────────────────────────────────────────────────

    def _add_edges(self, entity: dict[str, Any]) -> None:
        eid  = entity["id"]
        file = entity["file"]
        mod_id = f"{file}::__module__"

        # defined_in edges
        if entity["kind"] in ("function", "class") and mod_id in self.G:
            self._edge(eid, mod_id, "defined_in")

        # method_of edges: attach to the class if function name matches
        if entity["kind"] == "function":
            for other in self._entity_index.values():
                if (other["kind"] == "class"
                        and other["file"] == file
                        and entity["name"] in other.get("methods", [])):
                    self._edge(eid, other["id"], "method_of")
                    break

        # inherits edges
        if entity["kind"] == "class":
            for base in entity.get("bases", []):
                target = self._find_by_name(base, kind="class")
                if target:
                    self._edge(eid, target, "inherits")

        # imports edges (module → module)
        if entity["kind"] == "module":
            for imp in entity.get("imports", []):
                target = self._find_by_name(imp, kind="module")
                if target:
                    self._edge(eid, target, "imports")

        # calls edges
        if entity["kind"] in ("function", "class"):
            for called in entity.get("calls", []):
                target = self._find_by_name(called, kind="function")
                if target and target != eid:
                    self._edge(eid, target, "calls")

    def _edge(self, src: str, tgt: str, relation: str) -> None:
        if src in self.G and tgt in self.G:
            self.G.add_edge(src, tgt, relation=relation)

    def _find_by_name(self, name: str, kind: str | None = None) -> str | None:
        """Find a node id by short name (and optionally kind)."""
        for nid, data in self.G.nodes(data=True):
            if data.get("name") == name:
                if kind is None or data.get("kind") == kind:
                    return nid
        return None


# ── module-level singleton ────────────────────────────────────────────────────
kg = KnowledgeGraphBuilder()
