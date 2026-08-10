# ruff: noqa: E501  # Unicode escape literals keep the test file portable on Windows.

from sqlalchemy import select

from tutor_agent.db import ConversationCoachSession, KnowledgeObservation
from tutor_agent.repositories import (
    ConversationCoachRepository,
    KnowledgeInsightRepository,
    TutorRepository,
)
from tutor_agent.services.conversation import ConversationCoachService


class FakeConversationOllama:
    model = "fake-model"

    def __init__(self):
        self.chat_requests = []
        self.json_requests = []

    async def chat(self, messages):
        self.chat_requests.append(messages)
        return "\u5e97\u54e1\uff1a\u3053\u308c\u306f\u3044\u304f\u3089\u3067\u3059\u304b\u3002"

    async def chat_json(self, messages, schema):
        self.json_requests.append((messages, schema))
        return {
            "overall_feedback": "\u4f1a\u8bdd\u5185\u5bb9\u6e05\u695a\u3002",
            "strengths": ["\u6309\u573a\u666f\u4f7f\u7528\u4e86\u57fa\u672c\u8868\u8fbe\u3002"],
            "priority_corrections": ["\u6ce8\u610f\u4f7f\u7528\u3067\u3059\u304b\u8fdb\u884c\u63d0\u95ee\u3002"],
            "new_vocabulary": ["\u3044\u304f\u3089"],
            "next_recommendation": "\u4e0b\u6b21\u7ee7\u7eed\u7ec3\u4e60\u6570\u91cf\u548c\u4ef7\u683c\u8868\u8fbe\u3002",
            "weak_knowledge_tags": ["\u6570\u91cf\u548c\u4ef7\u683c\u8868\u8fbe"],
        }


def create_context(database):
    repository = TutorRepository()
    with database.session() as session:
        user = repository.get_or_create_user(session, open_id="ou_conversation")
        conversation = repository.get_or_create_conversation(
            session,
            user=user,
            chat_id="oc_conversation",
        )
        return user.id, conversation.id


async def test_starts_continues_and_ends_a_japanese_conversation(database):
    user_id, conversation_id = create_context(database)
    ollama = FakeConversationOllama()
    service = ConversationCoachService(
        database=database,
        repository=ConversationCoachRepository(),
        ollama=ollama,
        insight_repository=KnowledgeInsightRepository(),
    )

    started = await service.try_handle(
        user_id=user_id,
        conversation_id=conversation_id,
        text="\u5f00\u59cb\u65e5\u8bed\u4f1a\u8bdd N4 \u4fbf\u5229\u5e97\u8d2d\u7269 \u4e25\u683c\u7ea0\u9519",
    )
    assert started is not None
    assert "N4" in started.content
    assert "\u4fbf\u5229\u5e97" in started.content

    with database.session() as session:
        tutor_repository = TutorRepository()
        conversation = tutor_repository.get_or_create_conversation(
            session,
            user=tutor_repository.get_user(session, user_id=user_id),
            chat_id="oc_conversation",
        )
        tutor_repository.add_message(
            session,
            conversation=conversation,
            role="user",
            content="\u3053\u308c\u306f\u3044\u304f\u3089\u3067\u3059\u304b\u3002",
        )

    continued = await service.try_handle(
        user_id=user_id,
        conversation_id=conversation_id,
        text="\u3053\u308c\u306f\u3044\u304f\u3089\u3067\u3059\u304b\u3002",
    )
    assert continued is not None
    assert "\u5e97\u54e1" in continued.content
    assert "Scenario: \u4fbf\u5229\u5e97\u8d2d\u7269" in ollama.chat_requests[0][0]["content"]

    ended = await service.try_handle(
        user_id=user_id,
        conversation_id=conversation_id,
        text="\u7ed3\u675f\u65e5\u8bed\u4f1a\u8bdd",
    )
    assert ended is not None
    assert "\u65e5\u8bed\u4f1a\u8bdd\u7ec3\u4e60\u603b\u7ed3" in ended.content
    assert "\u4f60\u7528\u5f97\u597d\u7684\u5730\u65b9" in ended.content

    with database.session() as session:
        saved = session.scalar(select(ConversationCoachSession))
        observation = session.scalar(select(KnowledgeObservation))
    assert saved is not None
    assert observation is not None
    assert observation.source_type == "conversation"
    assert saved.status == "ended"
    assert saved.turn_count == 1


async def test_status_and_history_are_available_without_an_active_session(database):
    user_id, conversation_id = create_context(database)
    service = ConversationCoachService(
        database=database,
        repository=ConversationCoachRepository(),
        ollama=FakeConversationOllama(),
    )

    status = await service.try_handle(
        user_id=user_id,
        conversation_id=conversation_id,
        text="\u4f1a\u8bdd\u72b6\u6001",
    )
    history = await service.try_handle(
        user_id=user_id,
        conversation_id=conversation_id,
        text="\u4f1a\u8bdd\u8bb0\u5f55",
    )

    assert status is not None
    assert "\u6ca1\u6709\u8fdb\u884c\u4e2d" in status.content
    assert history is not None
    assert "\u8fd8\u6ca1\u6709" in history.content
