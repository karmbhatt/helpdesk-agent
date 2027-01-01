# Helpdesk Agent

An agentic RAG assistant for IT and HR questions. It answers from company documents with citations,
checks its own answers, and can open support tickets, but only after a person approves.

**Stack:** LangGraph · LangChain · Model Context Protocol (MCP) · ChromaDB · FastAPI · Streamlit · Docker

The company, documents and service statuses are sample data.

## How it works

```mermaid
flowchart LR
  U([User]) --> T[triage]
  T -- knowledge --> R[retrieve] --> G[grade]
  G -- relevant --> A[answer] --> V[verify]
  G -- nothing useful --> W[rewrite query] --> R
  G -- out of tries --> F
  V -- grounded --> F[finalize]
  V -- unsupported claim --> A
  T -- action --> X[act]
  X -- read-only tool --> M[(MCP tools)]
  X -- write tool --> H{human approval} -- approved --> M
  H -- rejected --> X
  M --> X
```

- **Corrective RAG.** Search results are graded before use. If nothing is useful, the query is
  rewritten and retried. Answers are checked against their sources, and an answer that fails twice
  is never shown.
- **Human in the loop.** Any tool not marked read-only pauses the graph. State is saved in SQLite,
  so an approval can arrive after a restart.
- **MCP tools.** The ticket system is a separate MCP server, reusable by any MCP client.
- **Identity stays out of the model's hands.** The server sets the ticket requester, so a prompt
  injection cannot act as another user.
- **Any LLM provider.** Change `LLM_MODEL` in `.env`.

## Run it

Needs Python 3.11+ and an OpenAI API key in `OPENAI_API_KEY` (or Ollama).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                # then set OPENAI_API_KEY
uvicorn app.api:app                                 # API docs: http://localhost:8000/docs
```

In a second terminal:

```bash
streamlit run ui.py                                 # http://localhost:8501
```

Or, with Docker: `docker compose up --build`

## Tests and evaluation

Neither needs an API key.

```bash
pytest
python -m evals.retrieval_eval
```

The tests run the real graph, API, MCP server and databases, with a scripted LLM.

Retrieval on 27 hand-written questions over 23 chunks:

| Mode | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| Keyword (BM25) | 0.41 | 0.59 | 0.49 |
| **Vector (default)** | **0.93** | **1.00** | **0.95** |
| Hybrid (RRF) | 0.63 | 0.85 | 0.76 |

Hybrid search is often recommended, but here it lost: users paraphrase ("holiday" for "vacation"),
so BM25 adds noise. Stemming and lower BM25 weights did not close the gap. The set is small, so
re-run the evaluation on your own documents; `RETRIEVAL_MODE` switches the mode.

## Layout

| Path | Purpose |
|---|---|
| `app/graph.py` | The agent: state, nodes, routing |
| `app/retrieval.py` | Chunking and search |
| `app/mcp_server.py` | Ticket tools over MCP |
| `app/api.py` | FastAPI endpoints `/chat` and `/approve` |
| `app/prompts.py` | All prompts |
| `ui.py` | Chat interface |
| `evals/` | Retrieval evaluation |

## Before production

- Replace the `X-User` header with real authentication. It is a demo and trusts the caller.
- Move from SQLite to Postgres to run more than one API instance.
- Add an evaluation of full answers with a real LLM. Only retrieval is measured today.
