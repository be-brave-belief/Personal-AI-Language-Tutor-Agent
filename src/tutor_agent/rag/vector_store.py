from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models


class VectorStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class SearchResult:
    text: str
    source_name: str
    location: str
    score: float
    tags: dict[str, object] = field(default_factory=dict)


class LocalQdrantStore:
    """Persistent Qdrant local mode, opened lazily to avoid locking unused knowledge storage."""

    def __init__(self, *, path: Path, collection: str) -> None:
        self.path = path
        self.collection = collection
        self._client: QdrantClient | None = None

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(path=str(self.path))
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def upsert_chunks(
        self,
        *,
        knowledge_item_id: int,
        source_name: str,
        chunks: list[tuple[str, str, int, dict[str, object]]],
        vectors: list[list[float]],
    ) -> None:
        if len(chunks) != len(vectors) or not chunks:
            raise VectorStoreError(
                "Chunks and embeddings must be non-empty and have identical lengths."
            )
        self._ensure_collection(len(vectors[0]))
        points = []
        for (chunk_text, location, index, tags), vector in zip(chunks, vectors, strict=True):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{knowledge_item_id}:{index}"))
            payload: dict[str, Any] = {
                "knowledge_item_id": knowledge_item_id,
                "source_name": source_name,
                "location": location,
                "chunk_index": index,
                "text": chunk_text,
                "tags": tags,
            }
            points.append(models.PointStruct(id=point_id, vector=vector, payload=payload))
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def delete_knowledge_item(self, knowledge_item_id: int) -> None:
        if not self.client.collection_exists(self.collection):
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="knowledge_item_id",
                        match=models.MatchValue(value=knowledge_item_id),
                    )
                ]
            ),
            wait=True,
        )

    def search(
        self,
        *,
        query_vector: list[float],
        limit: int,
        score_threshold: float,
        tag_filters: dict[str, str] | None = None,
    ) -> list[SearchResult]:
        if not self.client.collection_exists(self.collection):
            return []
        must = []
        for key, value in (tag_filters or {}).items():
            must.append(
                models.FieldCondition(
                    key=f"tags.{key}",
                    match=models.MatchValue(value=value),
                )
            )
        result = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=models.Filter(must=must) if must else None,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return [
            SearchResult(
                text=str(point.payload.get("text", "")),
                source_name=str(point.payload.get("source_name", "Unknown source")),
                location=str(point.payload.get("location", "")),
                score=float(point.score),
                tags=(
                    dict(point.payload.get("tags", {}))
                    if isinstance(point.payload.get("tags"), dict)
                    else {}
                ),
            )
            for point in result.points
            if point.payload
        ]

    def _ensure_collection(self, vector_size: int) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=vector_size, distance=models.Distance.COSINE
                ),
            )
            return
        collection = self.client.get_collection(self.collection)
        configured_size = collection.config.params.vectors.size
        if configured_size != vector_size:
            raise VectorStoreError(
                "Embedding dimension changed. Delete data/qdrant and re-import knowledge files."
            )
