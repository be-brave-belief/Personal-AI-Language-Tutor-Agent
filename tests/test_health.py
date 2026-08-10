from fastapi.testclient import TestClient

from tutor_agent.config import Settings
from tutor_agent.main import create_app
from tutor_agent.services.ollama import OllamaStatus


def test_health_and_ready_endpoints(tmp_path, monkeypatch):
    settings = Settings(
        DATABASE_URL=f"sqlite:///{tmp_path / 'health.db'}",
        QDRANT_PATH=tmp_path / "qdrant",
        KNOWLEDGE_DIR=tmp_path / "knowledge",
        FEISHU_ENABLED=False,
    )
    app = create_app(settings)

    async def healthy_status(*, model=None):
        return OllamaStatus(available=True, model_available=True)

    monkeypatch.setattr(app.state.ollama, "status", healthy_status)
    with TestClient(app) as client:
        health = client.get("/health")
        ready = client.get("/ready")

    assert health.status_code == 200
    assert health.json()["database"]["available"] is True
    assert health.json()["rag"]["embedding_model_available"] is True
    assert ready.json()["ready"] is True
