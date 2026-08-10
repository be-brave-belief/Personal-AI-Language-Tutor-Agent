from pathlib import Path

from tutor_agent.config import Settings
from tutor_agent.db import Database
from tutor_agent.rag.service import LocalRagService
from tutor_agent.rag.tags import KnowledgeTags
from tutor_agent.rag.vector_store import LocalQdrantStore
from tutor_agent.repositories import KnowledgeRepository


class FakeEmbeddingOllama:
    embedding_model = "fake-embed"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vectors.append(
                [
                    float("grammar" in text.lower()),
                    float("japanese" in text.lower()),
                    float(len(text) % 7),
                ]
            )
        return vectors


def build_service(tmp_path: Path) -> LocalRagService:
    settings = Settings(
        DATABASE_URL=f"sqlite:///{tmp_path / 'rag.db'}",
        KNOWLEDGE_DIR=tmp_path / "knowledge",
        QDRANT_PATH=tmp_path / "qdrant",
        RAG_CHUNK_SIZE=240,
        RAG_CHUNK_OVERLAP=30,
    )
    settings.ensure_local_directories()
    database = Database(settings.database_url)
    database.create_all()
    return LocalRagService(
        settings=settings,
        database=database,
        ollama=FakeEmbeddingOllama(),
        repository=KnowledgeRepository(),
        vector_store=LocalQdrantStore(
            path=settings.qdrant_path, collection=settings.rag_collection
        ),
    )


async def test_import_retrieve_and_skip_unchanged_document(tmp_path):
    service = build_service(tmp_path)
    source = service.settings.knowledge_dir / "japanese.txt"
    source.write_text("Japanese grammar: te iru expresses an ongoing action.", encoding="utf-8")

    first = await service.import_relative_path("japanese.txt")
    second = await service.import_relative_path("japanese.txt")
    results = await service.retrieve("Japanese grammar")

    assert first.status == "indexed"
    assert first.chunk_count == 1
    assert second.status == "unchanged"
    assert results
    assert results[0].source_name == "japanese.txt"
    service.vector_store.close()


async def test_structured_tags_filter_retrieval_and_are_listed(tmp_path):
    service = build_service(tmp_path)
    first = service.settings.knowledge_dir / "lesson-one.txt"
    second = service.settings.knowledge_dir / "lesson-two.txt"
    first.write_text("Japanese grammar te iru ongoing action.", encoding="utf-8")
    second.write_text("Japanese grammar te aru resulting state.", encoding="utf-8")

    await service.import_relative_path(
        "lesson-one.txt",
        tags_override=KnowledgeTags(
            language="ja",
            course="\u6d4b\u8bd5\u6559\u6750",
            level="N5",
            lesson="\u7b2c 1 \u8bfe",
            content_type="grammar",
            topics=["\u3066\u3044\u308b"],
        ),
    )
    await service.import_relative_path(
        "lesson-two.txt",
        tags_override=KnowledgeTags(
            language="ja",
            course="\u6d4b\u8bd5\u6559\u6750",
            level="N5",
            lesson="\u7b2c 2 \u8bfe",
            content_type="grammar",
            topics=["\u3066\u3042\u308b"],
        ),
    )

    results = await service.retrieve("\u65e5\u8bed N5 \u7b2c1\u8bfe \u8bed\u6cd5")
    listed = service.list_items()

    assert results
    assert results[0].source_name == "lesson-one.txt"
    assert results[0].tags["lesson"] == "\u7b2c 1 \u8bfe"
    assert any(item["tags"]["course"] == "\u6d4b\u8bd5\u6559\u6750" for item in listed)
    service.vector_store.close()
