from __future__ import annotations

import argparse
import asyncio

from tutor_agent.config import get_settings
from tutor_agent.db import Database
from tutor_agent.rag.service import LocalRagService, RagError
from tutor_agent.rag.vector_store import LocalQdrantStore
from tutor_agent.repositories import KnowledgeRepository
from tutor_agent.services.ollama import OllamaClient


def build_rag_service() -> LocalRagService:
    settings = get_settings()
    settings.ensure_local_directories()
    database = Database(settings.database_url)
    database.create_all()
    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        embedding_model=settings.embedding_model,
        timeout_seconds=settings.ollama_timeout_seconds,
    )
    return LocalRagService(
        settings=settings,
        database=database,
        ollama=ollama,
        repository=KnowledgeRepository(),
        vector_store=LocalQdrantStore(
            path=settings.qdrant_path, collection=settings.rag_collection
        ),
    )


async def run_ingest(relative_path: str | None, all_files: bool) -> int:
    service = build_rag_service()
    try:
        if all_files:
            results = await service.import_all()
            if not results:
                print("No supported documents found in data/knowledge.")
                return 0
            for result in results:
                print(f"{result.status}: {result.source_name} ({result.chunk_count} chunks)")
            return 0
        if relative_path is None:
            raise ValueError("Provide a relative file path or use --all.")
        result = await service.import_relative_path(relative_path)
        print(f"{result.status}: {result.source_name} ({result.chunk_count} chunks)")
        return 0
    except RagError as exc:
        print(f"Import failed: {exc}")
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import local files into the language tutor RAG store."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    ingest = subparsers.add_parser("ingest", help="Import one document from data/knowledge.")
    ingest.add_argument("relative_path", nargs="?", help="Path relative to data/knowledge.")
    ingest.add_argument(
        "--all", action="store_true", help="Import all supported files recursively."
    )
    args = parser.parse_args()

    if args.command == "ingest":
        raise SystemExit(asyncio.run(run_ingest(args.relative_path, args.all)))


if __name__ == "__main__":
    main()
