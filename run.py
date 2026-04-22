"""
run.py – Entry point for the Code Understanding System.
Run with:  python run.py
"""
import uvicorn
from backend.config import cfg

if __name__ == "__main__":
    print("\n" + "─" * 56)
    print("  🧠  CodeMind — Code Understanding System")
    print("─" * 56)
    print(f"  LLM:       {cfg.LLM_PROVIDER}  ({cfg.OLLAMA_MODEL if cfg.LLM_PROVIDER == 'ollama' else cfg.OPENAI_MODEL})")
    print(f"  Embeddings: {cfg.EMBEDDING_MODEL}")
    print(f"  Vector DB:  {cfg.CHROMA_DB_PATH}")
    print(f"  UI:         http://localhost:{cfg.PORT}")
    print("─" * 56 + "\n")

    uvicorn.run(
        "backend.api:app",
        host=cfg.HOST,
        port=cfg.PORT,
        reload=False,
        log_level="info",
    )
