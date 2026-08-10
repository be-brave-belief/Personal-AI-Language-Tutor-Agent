from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from tutor_agent.config import Settings
from tutor_agent.db import Database
from tutor_agent.rag.documents import DocumentExtractionError, chunk_sections, extract_sections
from tutor_agent.rag.tags import (
    KnowledgeTags,
    extract_query_terms,
    infer_chunk_tags,
    infer_document_tags,
    infer_query_filters,
)
from tutor_agent.rag.vector_store import LocalQdrantStore, SearchResult, VectorStoreError
from tutor_agent.repositories import KnowledgeRepository
from tutor_agent.services.ollama import OllamaClient, OllamaError

logger = logging.getLogger(__name__)


class RagError(RuntimeError):
    pass


@dataclass(frozen=True)
class KnowledgeImportResult:
    source_name: str
    chunk_count: int
    status: str
    tags: dict[str, object]


class LocalRagService:
    def __init__(
        self,
        *,
        settings: Settings,
        database: Database,
        ollama: OllamaClient,
        repository: KnowledgeRepository,
        vector_store: LocalQdrantStore,
    ) -> None:
        self.settings = settings
        self.database = database
        self.ollama = ollama
        self.repository = repository
        self.vector_store = vector_store

    async def import_relative_path(
        self, relative_path: str, tags_override: KnowledgeTags | None = None
    ) -> KnowledgeImportResult:
        candidate = (self.settings.knowledge_dir / relative_path).resolve()
        knowledge_root = self.settings.knowledge_dir.resolve()
        if not candidate.is_relative_to(knowledge_root):
            raise RagError("Only files inside KNOWLEDGE_DIR can be imported.")
        return await self.import_file(candidate, tags_override=tags_override)

    async def import_file(
        self, path: Path, tags_override: KnowledgeTags | None = None
    ) -> KnowledgeImportResult:
        if not path.is_file():
            raise RagError(f"Knowledge file does not exist: {path}")
        try:
            sections = await asyncio.to_thread(extract_sections, path)
        except DocumentExtractionError as exc:
            raise RagError(str(exc)) from exc
        chunks = chunk_sections(
            sections,
            chunk_size=self.settings.rag_chunk_size,
            overlap=self.settings.rag_chunk_overlap,
        )
        if not chunks:
            raise RagError(f"No readable text was extracted from '{path.name}'.")

        document_text = "\n".join(section.text for section in sections)
        auto_tags = infer_document_tags(path=path, text=document_text)
        document_tags = auto_tags.merge_override(tags_override)
        tag_payload = document_tags.payload()
        digest = self._document_digest(sections, tag_payload)
        source_path = str(path.resolve())

        with self.database.session() as session:
            current = self.repository.get_by_source_path(session, source_path=source_path)
            if current is not None and current.content_hash == digest:
                return KnowledgeImportResult(
                    source_name=current.source_name,
                    chunk_count=current.chunk_count,
                    status="unchanged",
                    tags=tag_payload,
                )

        try:
            vectors = await self.ollama.embed([chunk.text for chunk in chunks])
        except OllamaError as exc:
            raise RagError(
                f"Embedding model '{self.ollama.embedding_model}' is unavailable. "
                "Run the bootstrap script or `ollama pull` for that model."
            ) from exc

        with self.database.session() as session:
            item, changed = self.repository.create_or_update(
                session,
                source_path=source_path,
                source_name=path.name,
                source_type=path.suffix.lower().lstrip("."),
                content_hash=digest,
                chunk_count=len(chunks),
            )
            self.repository.upsert_metadata(
                session,
                knowledge_item_id=item.id,
                tags=tag_payload,
                source="manual" if tags_override is not None else "auto",
            )
            item_id = item.id

        try:
            if changed:
                await asyncio.to_thread(self.vector_store.delete_knowledge_item, item_id)
            vector_chunks = [
                (
                    chunk.text,
                    chunk.location,
                    chunk.index,
                    infer_chunk_tags(document_tags=document_tags, text=chunk.text).payload(),
                )
                for chunk in chunks
            ]
            await asyncio.to_thread(
                self.vector_store.upsert_chunks,
                knowledge_item_id=item_id,
                source_name=path.name,
                chunks=vector_chunks,
                vectors=vectors,
            )
        except VectorStoreError as exc:
            with self.database.session() as session:
                item = self.repository.get_by_source_path(session, source_path=source_path)
                if item is not None:
                    item.content_hash = f"failed:{digest}"
                    item.chunk_count = 0
            raise RagError(str(exc)) from exc

        logger.info(
            "knowledge_imported",
            extra={"source_name": path.name, "chunk_count": len(chunks), "tags": tag_payload},
        )
        return KnowledgeImportResult(
            source_name=path.name,
            chunk_count=len(chunks),
            status="indexed",
            tags=tag_payload,
        )

    async def import_all(self) -> list[KnowledgeImportResult]:
        results: list[KnowledgeImportResult] = []
        for path in sorted(self.settings.knowledge_dir.rglob("*")):
            if path.is_file():
                try:
                    results.append(await self.import_file(path))
                except RagError as exc:
                    logger.warning(
                        "knowledge_import_skipped", extra={"path": str(path), "reason": str(exc)}
                    )
        return results

    async def retrieve(self, query: str) -> list[SearchResult]:
        if not self.settings.rag_enabled or not query.strip():
            return []
        try:
            vectors = await self.ollama.embed([query])
            filters = infer_query_filters(query)
            limit = self.settings.rag_top_k * 3
            results = await asyncio.to_thread(
                self.vector_store.search,
                query_vector=vectors[0],
                limit=limit,
                score_threshold=self.settings.rag_score_threshold,
                tag_filters=filters or None,
            )
            if not results and filters:
                results = await asyncio.to_thread(
                    self.vector_store.search,
                    query_vector=vectors[0],
                    limit=limit,
                    score_threshold=self.settings.rag_score_threshold,
                    tag_filters=None,
                )
            return self._quality_rank(query=query, results=results, requested_filters=filters)
        except (OllamaError, RagError, VectorStoreError) as exc:
            logger.warning("rag_retrieval_unavailable", exc_info=exc)
            return []

    def list_items(self) -> list[dict[str, object]]:
        with self.database.session() as session:
            items = self.repository.list_items(session)
            response: list[dict[str, object]] = []
            for item in items:
                metadata = self.repository.get_metadata(session, knowledge_item_id=item.id)
                tags: dict[str, object] = {}
                metadata_source = "unindexed"
                if metadata is not None:
                    tags = {
                        "language": metadata.language,
                        "course": metadata.course,
                        "level": metadata.level,
                        "lesson": metadata.lesson,
                        "content_type": metadata.content_type,
                        "topics": json.loads(metadata.topics_json),
                    }
                    tags = {
                        key: value
                        for key, value in tags.items()
                        if value not in (None, "", [])
                    }
                    metadata_source = metadata.source
                response.append(
                    {
                        "id": item.id,
                        "source_name": item.source_name,
                        "source_type": item.source_type,
                        "chunk_count": item.chunk_count,
                        "updated_at": item.updated_at.isoformat(),
                        "tags": tags,
                        "metadata_source": metadata_source,
                    }
                )
            return response

    def _quality_rank(
        self,
        *,
        query: str,
        results: list[SearchResult],
        requested_filters: dict[str, str],
    ) -> list[SearchResult]:
        threshold = max(self.settings.rag_score_threshold, 0.55)
        terms = extract_query_terms(query)
        ranked: list[tuple[float, SearchResult]] = []
        for item in results:
            text_lower = item.text.lower()
            topics = " ".join(str(value) for value in item.tags.get("topics", [])).lower()
            overlap = sum(term in text_lower or term in topics for term in terms)
            tag_matches = sum(
                str(item.tags.get(key, "")).lower() == value.lower()
                for key, value in requested_filters.items()
            )
            effective_score = item.score + min(overlap, 3) * 0.03 + tag_matches * 0.02
            has_required_tag_match = not requested_filters or tag_matches > 0
            if item.score < threshold:
                continue
            if requested_filters and not has_required_tag_match and overlap == 0:
                continue
            ranked.append((effective_score, item))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in ranked[: self.settings.rag_top_k]]

    @staticmethod
    def _document_digest(sections, tags: dict[str, object]) -> str:
        content = "\n".join(f"{section.location}\n{section.text}" for section in sections)
        metadata = json.dumps(tags, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(f"{content}\n{metadata}".encode()).hexdigest()
