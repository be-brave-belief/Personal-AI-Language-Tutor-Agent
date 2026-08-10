from sqlalchemy import select

from tutor_agent.config import Settings
from tutor_agent.db import (
    KnowledgeObservation,
    KnowledgeState,
    UserProfile,
    VocabularyItem,
    VocabularyReview,
)
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import KnowledgeInsightRepository, LearningRepository, TutorRepository
from tutor_agent.services.learning import LearningService


class FakeLearningOllama:
    async def chat_json(self, messages, schema):
        return {
            "language": "Japanese",
            "reading": "tsukareru",
            "meaning": "to become tired",
            "example_sentence": "Shigoto de tsukaremashita.",
            "example_translation": "I became tired from work.",
        }


class FakeRetriever:
    async def retrieve(self, query):
        return [
            SearchResult(
                text="A textbook example for the requested word.",
                source_name="vocabulary.pdf",
                location="Page 4",
                score=0.9,
            )
        ]


def build_service(database):
    settings = Settings(DATABASE_URL=str(database.engine.url))
    return LearningService(
        settings=settings,
        database=database,
        repository=LearningRepository(),
        ollama=FakeLearningOllama(),
        retriever=FakeRetriever(),
        insight_repository=KnowledgeInsightRepository(),
    )


def create_user(database):
    repository = TutorRepository()
    with database.session() as session:
        return repository.get_or_create_user(session, open_id="ou_learning").id


async def test_profile_commands_persist_learning_profile(database):
    user_id = create_user(database)
    service = build_service(database)

    await service.try_handle(user_id=user_id, text="/goal pass JLPT N2")
    await service.try_handle(user_id=user_id, text="/daily 30")
    profile_reply = await service.try_handle(user_id=user_id, text="/profile")

    assert profile_reply is not None
    assert "pass JLPT N2" in profile_reply.content
    assert "30" in profile_reply.content
    with database.session() as session:
        profile = session.scalar(select(UserProfile))
    assert profile is not None
    assert profile.goal == "pass JLPT N2"
    assert profile.daily_minutes == 30


async def test_wordbook_and_spaced_review_flow(database):
    user_id = create_user(database)
    service = build_service(database)

    add_reply = await service.try_handle(user_id=user_id, text="/word add tsukareru")
    wordbook_reply = await service.try_handle(user_id=user_id, text="/words")
    review_reply = await service.try_handle(user_id=user_id, text="/review")
    submit_reply = await service.try_handle(user_id=user_id, text="/review-answer 1:known")

    assert add_reply is not None and "Wordbook entry saved" in add_reply.content
    assert wordbook_reply is not None and "tsukareru" in wordbook_reply.content
    assert review_reply is not None and "Vocabulary due for review" in review_reply.content
    assert submit_reply is not None and "Vocabulary review complete" in submit_reply.content

    with database.session() as session:
        word = session.scalar(select(VocabularyItem))
        review = session.scalar(select(VocabularyReview))
    assert word is not None
    assert word.repetitions == 1
    assert word.interval_days == 1
    assert review is not None and review.outcome == "known"


async def test_daily_summary_reports_new_word_and_review(database):
    user_id = create_user(database)
    service = build_service(database)

    await service.try_handle(user_id=user_id, text="/word add tsukareru")
    await service.try_handle(user_id=user_id, text="/review")
    await service.try_handle(user_id=user_id, text="/review-answer 1:again")
    summary = await service.try_handle(user_id=user_id, text="/summary")

    assert summary is not None
    assert "Vocabulary reviews: 1" in summary.content
    assert "New wordbook entries: 1" in summary.content


async def test_unknown_word_offer_requires_confirmation_before_saving(database):
    user_id = create_user(database)
    service = build_service(database)

    question = "\u4f59\u88d5\u662f\u4ec0\u4e48\u610f\u601d"
    offer = service.offer_auto_word(user_id=user_id, text=question)
    accepted = await service.try_handle(user_id=user_id, text="\u52a0\u5165\u5355\u8bcd")

    assert offer is not None
    assert "\u4f59\u88d5" in offer
    assert accepted is not None
    assert "Wordbook entry saved" in accepted.content
    with database.session() as session:
        item = session.scalar(select(VocabularyItem).where(VocabularyItem.word == "\u4f59\u88d5"))
    assert item is not None


async def test_self_reported_weakness_creates_local_observation_and_weak_point(database):
    user_id = create_user(database)
    service = build_service(database)

    service.capture_self_reported_weakness(
        user_id=user_id,
        text="\u6211\u603b\u662f\u5206\u4e0d\u6e05 \u306b \u548c \u3067",
    )

    with database.session() as session:
        observation = session.scalar(select(KnowledgeObservation))
        state = session.scalar(select(KnowledgeState))
    assert observation is not None
    assert "\u306b" in observation.knowledge_tag
    assert state is not None
    assert state.incorrect_count == 1

    history = await service.try_handle(user_id=user_id, text="/insights")
    assert history is not None
    assert "错误知识点记录" in history.content
