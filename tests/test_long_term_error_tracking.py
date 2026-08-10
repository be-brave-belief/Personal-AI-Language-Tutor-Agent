from sqlalchemy import select

from tutor_agent.config import Settings
from tutor_agent.db import KnowledgeErrorEvent
from tutor_agent.repositories import KnowledgeInsightRepository, LearningRepository, TutorRepository
from tutor_agent.services.learning import LearningService


class FakeOllama:
    async def chat_json(self, messages, schema):
        return {}


def create_user(database):
    with database.session() as session:
        return TutorRepository().get_or_create_user(session, open_id="ou_error_tracking").id


def test_error_events_keep_evidence_and_aggregate_sources(database):
    user_id = create_user(database)
    repository = KnowledgeInsightRepository()
    with database.session() as session:
        repository.record_observation(
            session,
            user_id=user_id,
            knowledge_tag="\u306b \u548c \u3067",
            source_type="writing",
            detail="\u4f5c\u6587\u4e2d\u52a9\u8bcd\u4f7f\u7528\u9519\u8bef",
        )
        repository.record_observation(
            session,
            user_id=user_id,
            knowledge_tag="\u306b \u548c \u3067",
            source_type="homework",
            detail="\u56fe\u7247\u4f5c\u4e1a\u7b2c1\u9898",
        )
        event = repository.record_error_event(
            session,
            user_id=user_id,
            knowledge_tag="\u306b \u548c \u3067",
            source_type="writing",
            source_id="writing-1:issue:1",
            original_text="\u5b66\u6821\u3067\u884c\u304d\u307e\u3059",
            corrected_text="\u5b66\u6821\u306b\u884c\u304d\u307e\u3059",
            explanation="\u79fb\u52a8\u76ee\u7684\u5730\u4f7f\u7528 \u306b\u3002",
        )
        assert event is not None
        items = repository.error_tracking(session, user_id=user_id)

    assert items[0]["knowledge_tag"] == "\u306b \u548c \u3067"
    assert items[0]["total_count"] == 1
    assert items[0]["unresolved_count"] == 1
    assert items[0]["source_counts"] == {"writing": 1, "homework": 1}
    assert items[0]["status"] == "\u91cd\u70b9\u5f3a\u5316"
    with database.session() as session:
        saved = session.scalar(select(KnowledgeErrorEvent))
    assert saved is not None
    assert saved.original_text == "\u5b66\u6821\u3067\u884c\u304d\u307e\u3059"
    assert saved.corrected_text == "\u5b66\u6821\u306b\u884c\u304d\u307e\u3059"


def test_error_tracking_command_reports_long_term_sources_and_reinforcement(database):
    user_id = create_user(database)
    repository = KnowledgeInsightRepository()
    with database.session() as session:
        for index in range(3):
            repository.record_error_event(
                session,
                user_id=user_id,
                knowledge_tag="\u3066\u3044\u308b \u548c \u3066\u3042\u308b",
                source_type="wrong_question",
                source_id=f"wrong-{index}",
                original_text="\u672c\u3092\u8aad\u3093\u3067\u3042\u308a\u307e\u3059",
                corrected_text="\u672c\u3092\u8aad\u3093\u3067\u3044\u307e\u3059",
                explanation="\u8fdb\u884c\u4e2d\u7684\u52a8\u4f5c\u4e0e\u7ed3\u679c\u72b6\u6001\u9700\u8981\u533a\u5206\u3002",
            )

    service = LearningService(
        settings=Settings(DATABASE_URL=str(database.engine.url)),
        database=database,
        repository=LearningRepository(),
        ollama=FakeOllama(),
        retriever=None,
        insight_repository=repository,
    )
    import asyncio
    reply = asyncio.run(service.try_handle(user_id=user_id, text="/learning-errors"))
    assert reply is not None
    assert "\u957f\u671f\u9519\u8bef\u8ffd\u8e2a" in reply.content
    assert "\u9519\u9898\u672c3\u6b21" in reply.content
    assert "\u5f3a\u5316\u5efa\u8bae" in reply.content
