# Local Operations

Run all commands from the project root:

```powershell
.\scripts\bootstrap.ps1
.\scripts\run.ps1
.\scripts\run.ps1 -Reload
.\scripts\verify.ps1
```

`run.ps1 -Reload` is for development only. It automatically restarts Uvicorn when Python source files change. Normal Feishu use should run without `-Reload`.

## First setup

1. Install Python 3.13, uv and Ollama.
2. Run `bootstrap.ps1`.
3. Put Feishu credentials only in `.env`.
4. Start the API with `run.ps1`.
5. Check `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/ready`.

## RAG update

Put supported documents under `data/knowledge/`, then import them with the CLI or the FastAPI knowledge import endpoints. The vector index is persistent; it is not rebuilt on every API start. Re-import only when documents change or metadata is corrected.

## Database update

`Database.create_all()` creates newly introduced tables in the existing SQLite database on startup. It does not delete existing records. Make a copy of `data/tutor.db` before manual database maintenance.

## Troubleshooting

- Ollama unavailable: start `ollama serve` and verify the configured model is installed.
- Model download timeout: retry `ollama pull <model>`; the API can start but model replies will be unavailable.
- Feishu bot silent: confirm the long connection is enabled, the app version is published to the current user, and the local API plus Ollama are running.
- RAG returns nothing: check the file is under `data/knowledge/` and run an import again.
