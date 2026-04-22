# CodeMind — AI-Powered Code Understanding System

> Query your codebase in natural language using **Knowledge Graphs + RAG + LLMs**.

---

## Architecture

```
Source Code  →  AST Parser  →  Knowledge Graph (NetworkX)
                           →  Vector Store (ChromaDB)
                                    ↓
User Query  →  Embedding  →  Similarity Search  →  KG Enrichment  →  LLM  →  Answer
```

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure the LLM

Copy and edit the environment file:

```bash
copy .env.example .env
```

**Option A – Ollama (local, free, default)**:
```bash
# Install Ollama: https://ollama.com
ollama pull llama3
# .env: LLM_PROVIDER=ollama
```

**Option B – OpenAI**:
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

**Option C – Groq (free tier)**:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
```

### 3. Start the Server

```bash
python run.py
```

Then open **http://localhost:8000** in your browser.

### 4. Index a Codebase

1. Go to the **Index** tab.
2. Enter the full path to any Python project directory.
3. Click **Index** and wait for completion.

### 5. Ask Questions!

Switch to the **Chat** tab and ask anything:

- *"Which function handles user authentication?"*
- *"What classes are defined and what do they inherit from?"*
- *"How is error handling implemented?"*
- *"Show me all functions that import requests"*

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/index` | `{"path": "/abs/path"}` → index a directory |
| `POST` | `/api/query` | `{"query": "..."}` → get an answer |
| `GET`  | `/api/graph` | Full knowledge graph JSON |
| `GET`  | `/api/subgraph/{node_id}` | 1-hop neighbours of a node |
| `GET`  | `/api/status` | Health + index statistics |

---

## Project Structure

```
.
├── backend/
│   ├── api.py          # FastAPI endpoints
│   ├── ast_parser.py   # Python AST → entities
│   ├── kg_builder.py   # NetworkX knowledge graph
│   ├── embedder.py     # Sentence-Transformers
│   ├── rag_engine.py   # ChromaDB vector store
│   ├── llm_engine.py   # Pluggable LLM (Ollama/OpenAI/Groq)
│   ├── query_handler.py# Orchestration pipeline
│   └── config.py       # Environment configuration
├── frontend/
│   ├── index.html      # SPA shell
│   ├── style.css       # Design system
│   └── app.js          # D3 graph + chat UI
├── data/               # Generated at runtime (ChromaDB + graph.json)
├── requirements.txt
├── .env.example
└── run.py              # Entry point
```

---

## Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `ollama` | `ollama` / `openai` / `groq` |
| `OLLAMA_MODEL` | `llama3` | Any model pulled via `ollama pull` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Any sentence-transformers model |
| `RETRIEVAL_TOP_K` | `6` | Top-K results from vector search |
| `CHROMA_DB_PATH` | `./data/chroma_db` | Persistent vector store path |
| `PORT` | `8000` | Server port |
