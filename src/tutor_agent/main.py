from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from tutor_agent.config import Settings, get_settings
from tutor_agent.db import Database
from tutor_agent.integrations.feishu import CardAction, FeishuLongConnection, build_today_task_card
from tutor_agent.logging_config import configure_logging
from tutor_agent.rag.service import LocalRagService, RagError
from tutor_agent.rag.tags import KnowledgeTags
from tutor_agent.rag.vector_store import LocalQdrantStore
from tutor_agent.repositories import (
    ConversationCoachRepository,
    HomeworkRepository,
    KnowledgeInsightRepository,
    KnowledgeRepository,
    LearningRepository,
    PlannerRepository,
    QuizRepository,
    ReminderRepository,
    TutorRepository,
    WebSearchRepository,
    WritingRepository,
)
from tutor_agent.schemas import IncomingMessage
from tutor_agent.services.conversation import ConversationCoachService
from tutor_agent.services.homework import HomeworkService
from tutor_agent.services.learning import LearningService
from tutor_agent.services.ollama import OllamaClient
from tutor_agent.services.planner import PlannerService
from tutor_agent.services.quiz import QuizService
from tutor_agent.services.reminder import ReminderScheduler, ReminderService
from tutor_agent.services.tutor import TutorService
from tutor_agent.services.web_research import WebResearchService
from tutor_agent.services.writing import WritingService

logger = logging.getLogger(__name__)


class KnowledgeImportRequest(BaseModel):
    relative_path: str = Field(
        min_length=1,
        description="Path relative to KNOWLEDGE_DIR, for example `japanese/grammar.pdf`.",
    )
    tags: KnowledgeTags | None = Field(
        default=None,
        description="Optional manual metadata override used to improve RAG retrieval.",
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    settings.ensure_local_directories()

    database = Database(settings.database_url)
    tutor_repository = TutorRepository()
    ollama = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        embedding_model=settings.embedding_model,
        timeout_seconds=settings.ollama_timeout_seconds,
        think=settings.ollama_think,
    )
    rag_service = LocalRagService(
        settings=settings,
        database=database,
        ollama=ollama,
        repository=KnowledgeRepository(),
        vector_store=LocalQdrantStore(
            path=settings.qdrant_path, collection=settings.rag_collection
        ),
    )
    quiz_service = QuizService(
        database=database,
        repository=QuizRepository(),
        ollama=ollama,
        retriever=rag_service if settings.rag_enabled else None,
        insight_repository=KnowledgeInsightRepository(),
    )
    learning_service = LearningService(
        settings=settings,
        database=database,
        repository=LearningRepository(),
        ollama=ollama,
        retriever=rag_service if settings.rag_enabled else None,
        insight_repository=KnowledgeInsightRepository(),
    )
    planner_service = PlannerService(
        settings=settings,
        database=database,
        planner_repository=PlannerRepository(),
        learning_repository=LearningRepository(),
        ollama=ollama,
        retriever=rag_service if settings.rag_enabled else None,
    )
    reminder_service = ReminderService(
        settings=settings,
        database=database,
        repository=ReminderRepository(),
        tutor_repository=tutor_repository,
        planner=planner_service,
    )
    writing_service = WritingService(
        database=database,
        repository=WritingRepository(),
        ollama=ollama,
        retriever=rag_service if settings.rag_enabled else None,
        insight_repository=KnowledgeInsightRepository(),
    )
    homework_service = HomeworkService(
        database=database,
        repository=HomeworkRepository(),
        ollama=ollama,
        vision_model=settings.vision_model,
        retriever=rag_service if settings.rag_enabled else None,
        insight_repository=KnowledgeInsightRepository(),
    )
    web_research_service = WebResearchService(
        settings=settings,
        database=database,
        repository=WebSearchRepository(),
    )
    conversation_coach_service = ConversationCoachService(
        database=database,
        repository=ConversationCoachRepository(),
        ollama=ollama,
        insight_repository=KnowledgeInsightRepository(),
    )
    tutor = TutorService(
        database=database,
        repository=tutor_repository,
        ollama=ollama,
        history_turns=settings.history_turns,
        retriever=rag_service if settings.rag_enabled else None,
        quiz_handler=quiz_service,
        learning_handler=learning_service,
        planner_handler=planner_service,
        reminder_handler=reminder_service,
        writing_handler=writing_service,
        homework_handler=homework_service,
        web_research_handler=web_research_service,
        conversation_coach_handler=conversation_coach_service,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        database.create_all()
        app.state.loop = asyncio.get_running_loop()
        app.state.feishu_connection = None
        app.state.reminder_scheduler = None

        async def send_today_card(*, open_id: str, user_id: int) -> None:
            connection = app.state.feishu_connection
            if connection is None:
                return
            snapshot = planner_service.today_task_snapshot(user_id=user_id)
            card = build_today_task_card(goal=snapshot.goal, tasks=snapshot.tasks)
            await asyncio.to_thread(
                connection.gateway.send_card,
                open_id=open_id,
                card=card,
            )

        async def process_incoming(incoming: IncomingMessage) -> None:
            connection = app.state.feishu_connection
            if incoming.image_key:
                if connection is None:
                    return
                try:
                    image_bytes = await asyncio.to_thread(
                        connection.gateway.download_image,
                        message_id=incoming.message_id,
                        image_key=incoming.image_key,
                    )
                except Exception as exc:
                    logger.warning("feishu_image_download_failed", exc_info=exc)
                    await asyncio.to_thread(
                        connection.gateway.send_text,
                        open_id=incoming.open_id,
                        content="\u56fe\u7247\u4e0b\u8f7d\u5931\u8d25\uff0c\u8bf7\u91cd\u65b0\u53d1\u9001\u4e00\u5f20\u6e05\u6670\u7684\u4f5c\u4e1a\u56fe\u7247\u3002",
                    )
                    return
                if len(image_bytes) > settings.max_image_bytes:
                    await asyncio.to_thread(
                        connection.gateway.send_text,
                        open_id=incoming.open_id,
                        content=(
                            "\u56fe\u7247\u6587\u4ef6\u8fc7\u5927\uff0c"
                            "\u5f53\u524d\u6700\u5927\u652f\u6301 "
                            f"{settings.max_image_bytes // (1024 * 1024)} MB\u3002"
                            "\u8bf7\u538b\u7f29\u540e\u91cd\u65b0\u53d1\u9001\u3002"
                        ),
                    )
                    return
                reply = await tutor.respond_image(incoming, image_bytes)
            else:
                reply = await tutor.respond(incoming)

            if reply is not None and connection is not None:
                if planner_service.is_today_request(incoming.text):
                    user_id = tutor.user_id_for_open_id(incoming.open_id)
                    if user_id is not None:
                        await send_today_card(open_id=incoming.open_id, user_id=user_id)
                        return
                await asyncio.to_thread(
                    connection.gateway.send_text,
                    open_id=incoming.open_id,
                    content=reply.content,
                )

        async def process_card_action(action: CardAction) -> None:
            user_id = tutor.user_id_for_open_id(action.open_id)
            if user_id is None:
                logger.warning("feishu_card_action_user_not_found")
                return
            if action.action == "complete_task" and action.task_id is not None:
                planner_service.complete_task_by_id(user_id=user_id, task_id=action.task_id)
            await send_today_card(open_id=action.open_id, user_id=user_id)

        async def send_scheduled_reminder(open_id: str, content: str) -> None:
            user_id = tutor.user_id_for_open_id(open_id)
            if user_id is None or app.state.feishu_connection is None:
                return
            await send_today_card(open_id=open_id, user_id=user_id)

        if settings.feishu_is_configured:
            connection = FeishuLongConnection(
                app_id=settings.feishu_app_id or "",
                app_secret=settings.feishu_app_secret or "",
                loop=app.state.loop,
                handler=process_incoming,
                card_action_handler=process_card_action,
            )
            app.state.feishu_connection = connection
            connection.start()
            scheduler = ReminderScheduler(
                reminder_service,
                send_scheduled_reminder,
                interval=settings.reminder_interval_seconds,
            )
            app.state.reminder_scheduler = scheduler
            scheduler.start()
        else:
            logger.warning("feishu_not_started_missing_configuration")

        yield
        if app.state.reminder_scheduler is not None:
            await app.state.reminder_scheduler.stop()
        rag_service.vector_store.close()

    app = FastAPI(
        title="Personal AI Language Tutor Agent",
        version="0.7.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.database = database
    app.state.ollama = ollama
    app.state.rag = rag_service
    app.state.tutor = tutor
    app.state.quiz = quiz_service
    app.state.learning = learning_service
    app.state.planner = planner_service
    app.state.reminder = reminder_service
    app.state.writing = writing_service
    app.state.homework = homework_service
    app.state.web_research = web_research_service
    app.state.conversation_coach = conversation_coach_service

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": "Personal AI Language Tutor Agent",
            "health": "/health",
            "ready": "/ready",
            "knowledge": "/knowledge/items",
            "docs": "/docs",
            "quiz_help": "Send /quiz <topic> <count> in Feishu.",
            "learning_help": "Use /profile, /word add, /review, /summary, and /insights in Feishu.",
            "planner_help": "Use /plan, /today, /task done, and /progress in Feishu.",
            "conversation_help": "Send 开始日语会话 N4 便利店购物 in Feishu.",
        }

    @app.get("/health")
    async def health() -> dict[str, object]:
        chat_status = await ollama.status()
        embedding_status = await ollama.status(model=settings.embedding_model)
        vision_status = await ollama.status(model=settings.vision_model)
        database_ok = database.ping()
        return {
            "status": "ok" if database_ok else "degraded",
            "database": {"available": database_ok},
            "ollama": {
                "available": chat_status.available,
                "model": settings.ollama_model,
                "model_available": chat_status.model_available,
                "detail": chat_status.detail,
            },
            "vision": {
                "model": settings.vision_model,
                "model_available": vision_status.model_available,
                "max_image_bytes": settings.max_image_bytes,
            },
            "web_search": {
                "enabled": settings.web_search_enabled,
                "configured": settings.web_search_is_configured,
                "provider": settings.web_search_provider,
                "mode": settings.web_search_mode,
            },
            "rag": {
                "enabled": settings.rag_enabled,
                "embedding_model": settings.embedding_model,
                "embedding_model_available": embedding_status.model_available,
                "knowledge_dir": str(settings.knowledge_dir),
                "collection": settings.rag_collection,
            },
            "feishu": {"configured": settings.feishu_is_configured},
        }

    @app.get("/ready")
    async def ready() -> dict[str, object]:
        chat_status = await ollama.status()
        embedding_status = await ollama.status(model=settings.embedding_model)
        vision_status = await ollama.status(model=settings.vision_model)
        rag_ready = not settings.rag_enabled or embedding_status.model_available
        database_ok = database.ping()
        ready_now = database_ok and chat_status.model_available and rag_ready
        return {
            "ready": ready_now,
            "requirements": {
                "database": database_ok,
                "chat_model": chat_status.model_available,
                "embedding_model": embedding_status.model_available,
                "rag": rag_ready,
                "vision_model": vision_status.model_available,
                "feishu": settings.feishu_is_configured,
            },
        }

    @app.get("/knowledge/items")
    async def list_knowledge_items() -> dict[str, object]:
        return {"items": rag_service.list_items(), "knowledge_dir": str(settings.knowledge_dir)}

    @app.post("/knowledge/import")
    async def import_knowledge(request: KnowledgeImportRequest) -> dict[str, object]:
        if not settings.rag_enabled:
            raise HTTPException(status_code=409, detail="RAG_ENABLED is false.")
        try:
            result = await rag_service.import_relative_path(
                request.relative_path,
                tags_override=request.tags,
            )
        except RagError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "source_name": result.source_name,
            "chunk_count": result.chunk_count,
            "status": result.status,
            "tags": result.tags,
        }

    @app.post("/knowledge/import-all")
    async def import_all_knowledge() -> dict[str, object]:
        if not settings.rag_enabled:
            raise HTTPException(status_code=409, detail="RAG_ENABLED is false.")
        results = await rag_service.import_all()
        return {
            "results": [
                {
                    "source_name": result.source_name,
                    "chunk_count": result.chunk_count,
                    "status": result.status,
                    "tags": result.tags,
                }
                for result in results
            ]
        }

    return app


app = create_app()
