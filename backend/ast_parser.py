"""
ast_parser.py – Walks a Python codebase and extracts structured code entities
using the built-in `ast` module.

Extracted entities
──────────────────
Each entity is a dict with at minimum:
    id          : globally unique string  "<file>::<qualname>"
    kind        : "function" | "class" | "module"
    name        : short name
    file        : relative path of source file
    line_start  : int
    line_end    : int
    docstring   : str or ""
    source      : raw source lines (str)
    calls       : list[str]   – names of functions called inside this entity
    imports     : list[str]   – modules imported inside this entity (for modules)
    bases       : list[str]   – base class names (for classes)
    methods     : list[str]   – method names (for classes)
    args        : list[str]   – argument names (for functions)
"""

from __future__ import annotations

import ast
import os
import textwrap
from pathlib import Path
from typing import Any

# ── helpers ────────────────────────────────────────────────────────────────────

def _get_docstring(node: ast.AST) -> str:
    return ast.get_docstring(node) or ""


def _get_source_lines(src_lines: list[str], node: ast.AST) -> str:
    """Return the raw source text for an AST node."""
    start = node.lineno - 1
    end   = getattr(node, "end_lineno", node.lineno)
    chunk = src_lines[start:end]
    return textwrap.dedent("".join(chunk)).strip()


def _collect_calls(node: ast.AST) -> list[str]:
    """Return all function/method names that are *called* within node."""
    names: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                names.append(func.id)
            elif isinstance(func, ast.Attribute):
                names.append(func.attr)
    return list(dict.fromkeys(names))   # deduplicate, preserve order


def _collect_imports(tree: ast.Module) -> list[str]:
    """Top-level imports from a module node."""
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mods.append(node.module)
    return list(dict.fromkeys(mods))


# ── main extractor ─────────────────────────────────────────────────────────────

class CodeParser:
    """Parse an entire directory tree of Python files."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    # ── public API ─────────────────────────────────────────────────────────────

    def parse(self) -> list[dict[str, Any]]:
        """Walk the directory and return a flat list of code entities."""
        entities: list[dict[str, Any]] = []
        for py_file in self._iter_python_files():
            try:
                entities.extend(self._parse_file(py_file))
            except SyntaxError:
                pass        # skip files that can't be parsed

        # Final dedup – keep first occurrence of any id
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for e in entities:
            if e["id"] not in seen:
                seen.add(e["id"])
                unique.append(e)
        return unique

    # ── internals ──────────────────────────────────────────────────────────────

    def _iter_python_files(self):
        ignored = {".git", "__pycache__", ".venv", "venv", "node_modules", ".mypy_cache"}
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in ignored]
            for fn in filenames:
                if fn.endswith(".py"):
                    yield Path(dirpath) / fn

    def _rel(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)

    def _parse_file(self, path: Path) -> list[dict[str, Any]]:
        src = path.read_text(encoding="utf-8", errors="replace")
        src_lines = src.splitlines(keepends=True)
        tree = ast.parse(src, filename=str(path))
        rel  = self._rel(path)
        module_name = rel.replace(os.sep, ".").removesuffix(".py")

        entities: list[dict[str, Any]] = []

        # ── module-level entity ────────────────────────────────────────────────
        entities.append({
            "id":         f"{rel}::__module__",
            "kind":       "module",
            "name":       module_name,
            "file":       rel,
            "line_start": 1,
            "line_end":   len(src_lines),
            "docstring":  _get_docstring(tree),
            "source":     src[:3000],          # truncate large files
            "calls":      [],
            "imports":    _collect_imports(tree),
            "bases":      [],
            "methods":    [],
            "args":       [],
        })

        # ── classes ────────────────────────────────────────────────────────────
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                method_names = [
                    n.name for n in ast.walk(node)
                    if isinstance(n, ast.FunctionDef) or isinstance(n, ast.AsyncFunctionDef)
                ]
                bases = []
                for b in node.bases:
                    if isinstance(b, ast.Name):
                        bases.append(b.id)
                    elif isinstance(b, ast.Attribute):
                        bases.append(b.attr)

                entities.append({
                    "id":         f"{rel}::{node.name}:L{node.lineno}",
                    "kind":       "class",
                    "name":       node.name,
                    "file":       rel,
                    "line_start": node.lineno,
                    "line_end":   getattr(node, "end_lineno", node.lineno),
                    "docstring":  _get_docstring(node),
                    "source":     _get_source_lines(src_lines, node)[:2000],
                    "calls":      _collect_calls(node),
                    "imports":    [],
                    "bases":      bases,
                    "methods":    method_names,
                    "args":       [],
                })

        # ── functions (top-level + methods) ────────────────────────────────────
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                entities.append({
                    "id":         f"{rel}::{node.name}:L{node.lineno}",
                    "kind":       "function",
                    "name":       node.name,
                    "file":       rel,
                    "line_start": node.lineno,
                    "line_end":   getattr(node, "end_lineno", node.lineno),
                    "docstring":  _get_docstring(node),
                    "source":     _get_source_lines(src_lines, node)[:2000],
                    "calls":      _collect_calls(node),
                    "imports":    [],
                    "bases":      [],
                    "methods":    [],
                    "args":       args,
                })

        return entities


# ── convenience function ───────────────────────────────────────────────────────

def parse_directory(path: str | Path) -> list[dict[str, Any]]:
    """Public entry-point: parse all Python files under `path`."""
    return CodeParser(path).parse()
