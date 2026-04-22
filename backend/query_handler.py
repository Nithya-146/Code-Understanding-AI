"""
query_handler.py – Orchestrates the full RAG + Knowledge Graph + LLM pipeline.

Flow
────
1.  Receive user query string.
2.  Retrieve top-k similar code entities from ChromaDB (RAG).
3.  For each retrieved entity, fetch its 1-hop Knowledge Graph neighbours.
4.  Build a structured prompt with: query + code snippets + KG relationships.
5.  Send to LLM  →  if LLM unavailable, generate a structured template answer.
6.  Return QueryResult with answer, evidence refs, subgraph, and llm_used flag.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Any

from .rag_engine  import rag
from .kg_builder  import kg
from . import llm_engine


# ─────────────────────────────────────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Evidence:
    """A single evidence reference attached to a query result."""
    entity_id:  str
    name:       str
    kind:       str
    file:       str
    line_start: int
    line_end:   int
    score:      float
    snippet:    str
    relations:  list[dict[str, str]] = field(default_factory=list)


@dataclass
class QueryResult:
    query:    str
    answer:   str
    evidence: list[Evidence]
    subgraph: dict[str, Any]     # nodes + edges for the frontend
    llm_used: bool = False        # False when template fallback was used


# ─────────────────────────────────────────────────────────────────────────────
# LLM prompt construction
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an expert software engineering assistant that answers questions about
a codebase. You receive:
  1. A developer's natural-language question.
  2. Relevant code snippets retrieved from the codebase (with file paths and
     line numbers).
  3. Knowledge-graph relationships showing how the retrieved entities connect
     to other parts of the codebase.

Rules:
- Answer the question directly and concisely.
- Always cite specific function/class names using backticks and include their
  file paths and line numbers.
- Describe relationships between entities (e.g. "X calls Y", "X inherits Z").
- If the retrieved context is insufficient, say so honestly.
- Use markdown in your answer (bold names, code backticks, bullet lists, h3 headings).
- Do NOT invent code that is not present in the provided context.
- Keep the answer under 400 words unless the question demands more detail.
"""


def _build_prompt(query: str, hits: list[dict], kg_lines: list[str]) -> str:
    """Build the final prompt string sent to the LLM."""
    snippet_blocks: list[str] = []
    for i, h in enumerate(hits, 1):
        block = (
            f"### [{i}] {h['kind'].upper()}: `{h['name']}`\n"
            f"**File:** `{h['file']}` · Lines {h['line_start']}–{h['line_end']} "
            f"· Similarity: {h['score']:.0%}\n"
        )
        if h.get("args"):
            block += f"**Args:** `{', '.join(h['args'])}`\n"
        if h.get("bases"):
            block += f"**Inherits:** `{', '.join(h['bases'])}`\n"
        if h.get("calls"):
            block += f"**Calls:** `{', '.join(h['calls'][:6])}`\n"
        if h.get("docstring"):
            block += f"**Docstring:** {h['docstring']}\n"
        if h.get("source"):
            block += f"```python\n{h['source'][:800]}\n```\n"
        snippet_blocks.append(block)

    context_section = "\n---\n".join(snippet_blocks) if snippet_blocks else "(no matches found)"
    kg_section      = "\n".join(kg_lines) if kg_lines else "(no graph relationships found)"

    return textwrap.dedent(f"""\
        {_SYSTEM_PROMPT}

        ══════════════════════════════════════════
        DEVELOPER QUESTION:
        {query}

        ══════════════════════════════════════════
        RETRIEVED CODE CONTEXT (ranked by relevance):
        {context_section}

        ══════════════════════════════════════════
        KNOWLEDGE GRAPH RELATIONSHIPS:
        {kg_section}

        ══════════════════════════════════════════
        Answer the question above. Cite names, files, and line numbers.
    """)


# ─────────────────────────────────────────────────────────────────────────────
# Smart offline fallback
# ─────────────────────────────────────────────────────────────────────────────

_KIND_EMOJI = {"function": "🔧", "class": "🏗️", "module": "📦"}
_KIND_VERB  = {"function": "function", "class": "class", "module": "module"}


def _template_answer(query: str, hits: list[dict], kg_lines: list[str]) -> str:
    """
    Generate a well-structured markdown answer purely from RAG + KG data.
    Used when the LLM provider is offline or unavailable.
    """
    if not hits:
        return (
            "No relevant code entities were found for your query. "
            "Please index a codebase first using the **Index** tab, then try again."
        )

    # ── group hits by kind ───────────────────────────────────────────────────
    by_kind: dict[str, list[dict]] = {}
    for h in hits:
        by_kind.setdefault(h["kind"], []).append(h)

    lines: list[str] = [
        f"### 🔍 Query Results for: *\"{query}\"*\n",
        f"Found **{len(hits)} relevant code entities** across "
        f"{len({h['file'] for h in hits})} file(s).\n",
    ]

    # ── per-kind sections ────────────────────────────────────────────────────
    for kind, items in by_kind.items():
        emoji = _KIND_EMOJI.get(kind, "📄")
        lines.append(f"\n#### {emoji} {kind.capitalize()}s\n")
        for h in items:
            score_bar = "█" * int(h["score"] * 10) + "░" * (10 - int(h["score"] * 10))
            lines.append(f"**`{h['name']}`** — `{h['file']}` (L{h['line_start']}–{h['line_end']})")
            lines.append(f"Relevance: `{score_bar}` {h['score']:.0%}")
            if h.get("docstring"):
                lines.append(f"> {h['docstring'][:200]}")
            if h.get("args") and kind == "function":
                lines.append(f"Parameters: `{', '.join(h['args'])}`")
            if h.get("bases") and kind == "class":
                lines.append(f"Inherits from: `{', '.join(h['bases'])}`")
            if h.get("calls"):
                top_calls = h["calls"][:5]
                lines.append(f"Calls: {', '.join(f'`{c}`' for c in top_calls)}")
            lines.append("")

    # ── KG relationship summary ──────────────────────────────────────────────
    if kg_lines:
        lines.append("\n#### 🕸️ Knowledge Graph Relationships\n")
        for ln in kg_lines[:20]:
            if ln.startswith("\nRelations for"):
                lines.append(f"\n**{ln.strip()}**")
            else:
                lines.append(f"- {ln.strip()}")
        lines.append("")

    # ── fallback notice ──────────────────────────────────────────────────────
    lines.append(
        "\n---\n"
        "> 💡 **LLM offline** — this answer was generated from RAG + Knowledge Graph data "
        "directly. For natural language explanations, start Ollama (`ollama serve`) "
        "or configure an OpenAI/Groq API key in `.env`."
    )

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# KG context builder
# ─────────────────────────────────────────────────────────────────────────────

def _kg_context_for_hit(hit: dict) -> list[str]:
    """Fetch up to 8 KG relations for a single retrieved entity."""
    relations = kg.node_relations(hit["id"])
    lines: list[str] = []
    for rel in relations[:8]:
        direction = "→" if not rel["relation"].startswith("<-") else "←"
        rel_name  = rel["relation"].lstrip("<-")
        lines.append(
            f"  `{hit['name']}` {direction} [{rel_name}] `{rel['target']}` ({rel['target_kind']})"
        )
    return lines


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def answer_query(query: str, top_k: int | None = None) -> QueryResult:
    """
    Full pipeline: RAG retrieval → KG enrichment → LLM (or template fallback).
    Returns a QueryResult dataclass.
    """
    # 1. Retrieve from vector store
    hits = rag.retrieve(query, top_k=top_k)

    # 2. Enrich with KG context
    kg_lines: list[str] = []
    all_node_ids: set[str] = set()

    for hit in hits:
        kg_lines.append(f"\nRelations for `{hit['name']}` ({hit['file']}):")
        kg_lines.extend(_kg_context_for_hit(hit))
        all_node_ids.add(hit["id"])

    # 3. Build structured evidence list
    evidence: list[Evidence] = [
        Evidence(
            entity_id  = hit["id"],
            name       = hit["name"],
            kind       = hit["kind"],
            file       = hit["file"],
            line_start = hit["line_start"],
            line_end   = hit["line_end"],
            score      = hit["score"],
            snippet    = (hit.get("source") or "")[:600],
            relations  = kg.node_relations(hit["id"])[:6],
        )
        for hit in hits
    ]

    # 4. Build subgraph (union of 1-hop neighbours for all hit nodes)
    sub_nodes: dict[str, Any] = {}
    sub_edges: list[dict]     = []
    for nid in all_node_ids:
        sub = kg.neighbours(nid, depth=1)
        for n in sub["nodes"]:
            sub_nodes[n["id"]] = n
        sub_edges.extend(sub["edges"])

    seen_edges:   set[tuple]  = set()
    unique_edges: list[dict]  = []
    for e in sub_edges:
        key = (e["source"], e["target"], e["relation"])
        if key not in seen_edges:
            seen_edges.add(key)
            unique_edges.append(e)

    subgraph = {"nodes": list(sub_nodes.values()), "edges": unique_edges}

    # 5. No hits → early return
    if not hits:
        return QueryResult(
            query    = query,
            answer   = _template_answer(query, [], kg_lines),
            evidence = [],
            subgraph = subgraph,
            llm_used = False,
        )

    # 6. Try LLM → fall back to template if offline/error
    prompt = _build_prompt(query, hits, kg_lines)
    llm_text, llm_ok = llm_engine.generate_with_status(prompt)

    if llm_ok:
        answer   = llm_text
        llm_used = True
    else:
        answer   = _template_answer(query, hits, kg_lines)
        llm_used = False

    return QueryResult(
        query    = query,
        answer   = answer,
        evidence = evidence,
        subgraph = subgraph,
        llm_used = llm_used,
    )
