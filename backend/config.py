"""
config.py – Central runtime configuration loaded from environment variables.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root (two levels up from this file)
_root = Path(__file__).resolve().parent.parent
load_dotenv(_root / ".env", override=False)


class Config:
    # ── LLM ────────────────────────────────────────────────────────────
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama")          # ollama | openai | groq

    OLLAMA_HOST: str  = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3")

    OPENAI_API_KEY: str  = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str    = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str   = os.getenv("GROQ_MODEL", "llama3-70b-8192")

    # ── Embeddings ──────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # ── Vector DB ───────────────────────────────────────────────────────
    CHROMA_DB_PATH: str  = os.getenv("CHROMA_DB_PATH", str(_root / "data" / "chroma_db"))
    CHROMA_COLLECTION: str = "code_entities"

    # ── Retrieval ───────────────────────────────────────────────────────
    RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "6"))

    # ── Graph ───────────────────────────────────────────────────────────
    GRAPH_JSON_PATH: str = str(_root / "data" / "graph.json")

    # ── Server ──────────────────────────────────────────────────────────
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))


cfg = Config()
