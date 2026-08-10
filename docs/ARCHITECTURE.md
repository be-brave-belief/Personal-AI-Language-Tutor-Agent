# Architecture

```text
Feishu private message
        |
        v
src/tutor_agent/integrations/feishu.py
        |
        v
src/tutor_agent/services/tutor.py  ---- command routing ----> quiz / learning / writing / homework / planner
        |
        +--> local RAG (Qdrant + SQLite metadata)
        +--> local Ollama model client
        +--> SQLite repositories
        +--> optional web-research fallback
```

## Source layout

- `src/tutor_agent/main.py`: application wiring and FastAPI lifecycle
- `src/tutor_agent/config.py`: environment-backed settings
- `src/tutor_agent/db.py`: SQLAlchemy models and database lifecycle
- `src/tutor_agent/repositories.py`: persistence queries and write operations
- `src/tutor_agent/integrations/`: Feishu adapter and cards
- `src/tutor_agent/rag/`: document extraction, metadata and vector retrieval
- `src/tutor_agent/services/`: business services and model clients
- `tests/`: unit and integration tests
- `scripts/`: Windows bootstrap, run and verification commands
- `docs/phases/`: historical and current feature specifications

## Error boundaries

- A model or RAG failure returns a user-facing plain-text fallback; it does not expose secrets.
- Uncertain image homework is not treated as an error.
- Quiz answers are not recorded until all answers are submitted.
- A quiz is not persisted until the quality gate approves it.
- Local database and vector index are never sent to a cloud service by default.
