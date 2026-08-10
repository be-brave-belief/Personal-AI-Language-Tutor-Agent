from sqlalchemy import select

from tutor_agent.db import KnowledgeObservation, WritingSubmission
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import KnowledgeInsightRepository, TutorRepository, WritingRepository
from tutor_agent.services.writing import WritingService


class FakeWritingOllama:
    model = "fake-model"

    async def chat_json(self, messages, schema):
        return {
            "overall_score": 82,
            "grammar_score": 80,
            "vocabulary_score": 78,
            "naturalness_score": 86,
            "summary": "意思清楚，个别表达可以更自然。",
            "corrected_text": "昨日、友達と映画を見ました。",
            "natural_version": "昨日は友達と一緒に映画を見に行きました。",
            "knowledge_tags": ["に と で"],
            "issues": [
                {
                    "original": "友達と映画を見ました",
                    "correction": "友達と一緒に映画を見ました",
                    "explanation": "一緒に可以更明确表达共同进行动作。",
                }
            ],
        }


class FakeRetriever:
    async def retrieve(self, query):
        return [
            SearchResult(
                text="第 1 课：昨日は友達と映画を見ました。",
                source_name="writing-notes.pdf",
                location="Page 8",
                score=0.9,
            )
        ]


def create_user(database):
    with database.session() as session:
        return TutorRepository().get_or_create_user(session, open_id="ou_writing").id


async def test_japanese_writing_feedback_is_saved_locally_and_history_is_available(database):
    user_id = create_user(database)
    service = WritingService(
        database=database,
        repository=WritingRepository(),
        ollama=FakeWritingOllama(),
        retriever=FakeRetriever(),
        insight_repository=KnowledgeInsightRepository(),
    )

    reply = await service.try_handle(
        user_id=user_id,
        text="批改作文 昨日、友達と映画を見ました。",
    )
    history = await service.try_handle(user_id=user_id, text="作文记录")

    assert reply is not None
    assert "综合评分：82 分" in reply.content
    assert "更自然的表达" in reply.content
    assert "writing-notes.pdf (Page 8)" in reply.content
    assert history is not None
    assert "最近作文批改记录" in history.content

    with database.session() as session:
        submission = session.scalar(select(WritingSubmission))
        observation = session.scalar(select(KnowledgeObservation))
    assert submission is not None
    assert observation is not None
    assert observation.knowledge_tag == "に と で"
    assert submission.overall_score == 82
