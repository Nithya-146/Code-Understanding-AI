"""
llm_engine.py – Pluggable LLM wrapper.

Supported providers (set LLM_PROVIDER in .env):
  - "ollama"  : local Ollama server  (default)
  - "openai"  : OpenAI API
  - "groq"    : Groq API (OpenAI-compatible)

Public API
──────────
  generate(prompt: str) → str
  is_available() → bool
"""

from __future__ import annotations

import json
import os
from typing import Any

import requests

from .config import cfg


# ─────────────────────────────────────────────────────────────────────────────
# Provider implementations
# ─────────────────────────────────────────────────────────────────────────────

class _OllamaProvider:
    def __init__(self) -> None:
        self.host  = cfg.OLLAMA_HOST
        self.model = cfg.OLLAMA_MODEL

    def generate(self, prompt: str) -> str:
        url = f"{self.host}/api/generate"
        payload = {
            "model":  self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 1024},
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
        except requests.exceptions.ConnectionError:
            return (
                "⚠️ Ollama is not running. Start it with `ollama serve` "
                f"and ensure the model `{self.model}` is pulled."
            )
        except Exception as e:
            return f"⚠️ Ollama error: {e}"

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            return r.status_code == 200
        except Exception:
            return False


class _OpenAIProvider:
    def __init__(self) -> None:
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=cfg.OPENAI_API_KEY)
        except ImportError:
            self._client = None
        self.model = cfg.OPENAI_MODEL

    def generate(self, prompt: str) -> str:
        if not self._client:
            return "⚠️ openai package not installed. Run: pip install openai"
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=1024,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"⚠️ OpenAI error: {e}"

    def is_available(self) -> bool:
        return bool(cfg.OPENAI_API_KEY)


class _GroqProvider:
    def __init__(self) -> None:
        try:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=cfg.GROQ_API_KEY,
                base_url="https://api.groq.com/openai/v1",
            )
        except ImportError:
            self._client = None
        self.model = cfg.GROQ_MODEL

    def generate(self, prompt: str) -> str:
        if not self._client:
            return "⚠️ openai package not installed. Run: pip install openai"
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=1024,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"⚠️ Groq error: {e}"

    def is_available(self) -> bool:
        return bool(cfg.GROQ_API_KEY)


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def _make_provider():
    provider_name = cfg.LLM_PROVIDER.lower()
    if provider_name == "openai":
        return _OpenAIProvider()
    if provider_name == "groq":
        return _GroqProvider()
    return _OllamaProvider()     # default


_provider = _make_provider()


def generate(prompt: str) -> str:
    """Generate an answer from the configured LLM."""
    return _provider.generate(prompt)


def generate_with_status(prompt: str) -> tuple[str, bool]:
    """
    Generate an answer and also return whether it succeeded.
    Returns (response_text, ok: bool).
    'ok' is False if the LLM is unreachable or returned an error string.
    """
    text = _provider.generate(prompt)
    ok   = not is_error_response(text)
    return text, ok


def is_error_response(text: str) -> bool:
    """Return True if `text` looks like an LLM error / offline message."""
    if not text:
        return True
    lower = text.lower()
    error_markers = [
        "⚠️",
        "ollama is not running",
        "ollama error",
        "openai error",
        "groq error",
        "not installed",
        "connectionerror",
        "connection refused",
    ]
    return any(m in lower for m in error_markers)


def is_available() -> bool:
    """Check whether the configured LLM provider is reachable."""
    return _provider.is_available()


def provider_info() -> dict[str, str]:
    """Return which provider + model is in use."""
    if isinstance(_provider, _OpenAIProvider):
        return {"provider": "openai", "model": cfg.OPENAI_MODEL}
    if isinstance(_provider, _GroqProvider):
        return {"provider": "groq", "model": cfg.GROQ_MODEL}
    return {"provider": "ollama", "model": cfg.OLLAMA_MODEL}
