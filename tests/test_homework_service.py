# ruff: noqa: E501  # Unicode escape literals keep the test source ASCII-safe on Windows.

from sqlalchemy import select

from tutor_agent.db import HomeworkSubmission, KnowledgeObservation
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import HomeworkRepository, KnowledgeInsightRepository, TutorRepository
from tutor_agent.services.homework import HomeworkService


class FakeVisionOllama:
    async def chat_json_with_image(self, messages, image_bytes, schema, *, model):
        assert image_bytes == b"fake-image"
        assert model == "fake-vision"
        assert messages[-1]["role"] == "user"
        return {
            "detected_language": "ja",
            "homework_type": "\u65e5\u8bed\u8bed\u6cd5\u7ec3\u4e60",
            "ocr_text": "\u3053\u306e\u672c\u3092\u8aad\u3093\u3067\u3044\u307e\u3059\u3002",
            "overall_feedback": "\u7b54\u6848\u53ef\u4ee5\u770b\u6e05\uff0c\u8bf7\u6ce8\u610f\u52a8\u8bcd\u53d8\u5f62\u3002",
            "items": [
                {
                    "item_number": "1",
                    "prompt": "\u300c\u8aad\u3080\u300d\u7684\u3066\u3044\u308b\u5f62",
                    "learner_answer": "\u8aad\u3093\u3067\u3044\u307e\u3059",
                    "reference_answer": "\u8aad\u3093\u3067\u3044\u307e\u3059",
                    "verdict": "correct",
                    "feedback": "\u6b63\u786e\u3002",
                    "corrected_answer": "",
                }
            ],
        }


class FailingVisionOllama:
    async def chat_json_with_image(self, *args, **kwargs):
        from tutor_agent.services.ollama import OllamaError

        raise OllamaError("offline")


class FakeRetriever:
    async def retrieve(self, query):
        assert "\u8aad\u3093\u3067\u3044\u307e\u3059" in query
        return [
            SearchResult(
                text="\u7b2c 1 \u8bfe\uff1a\u3066\u3044\u308b\u8868\u793a\u8fdb\u884c\u4e2d\u3002",
                source_name="grammar.pdf",
                location="\u7b2c 1 \u8bfe\uff0cPage 8",
                score=0.91,
            )
        ]


def create_user(database):
    with database.session() as session:
        return TutorRepository().get_or_create_user(session, open_id="ou_homework").id


async def test_image_homework_is_saved_and_formats_feedback(database):
    user_id = create_user(database)
    service = HomeworkService(
        database=database,
        repository=HomeworkRepository(),
        ollama=FakeVisionOllama(),
        vision_model="fake-vision",
        retriever=FakeRetriever(),
    )

    reply = await service.analyze(
        user_id=user_id,
        message_id="msg-homework-1",
        image_bytes=b"fake-image",
    )

    assert "\u56fe\u7247\u4f5c\u4e1a\u8bc6\u522b\u4e0e\u6279\u6539" in reply.content
    assert "\u4f60\u7684\u7b54\u6848" in reply.content
    assert "grammar.pdf" in reply.content
    with database.session() as session:
        submission = session.scalar(select(HomeworkSubmission))
    assert submission is not None
    assert submission.ocr_text == "\u3053\u306e\u672c\u3092\u8aad\u3093\u3067\u3044\u307e\u3059\u3002"
    assert submission.message_id == "msg-homework-1"


async def test_image_homework_reports_missing_vision_model_without_saving(database):
    user_id = create_user(database)
    service = HomeworkService(
        database=database,
        repository=HomeworkRepository(),
        ollama=FailingVisionOllama(),
        vision_model="missing-vision",
    )

    reply = await service.analyze(
        user_id=user_id,
        message_id="msg-homework-fail",
        image_bytes=b"fake-image",
    )

    assert "missing-vision" in reply.content
    with database.session() as session:
        assert session.scalar(select(HomeworkSubmission)) is None


async def test_incorrect_homework_records_confirmed_knowledge_tags(database):
    class IncorrectVisionOllama:
        async def chat_json_with_image(self, *args, **kwargs):
            return {
                "detected_language": "ja",
                "homework_type": "\u8bed\u6cd5\u7ec3\u4e60",
                "ocr_text": "\u3066\u3044\u308b",
                "overall_feedback": "\u9700\u8981\u590d\u4e60\u3002",
                "items": [
                    {
                        "item_number": "1",
                        "prompt": "\u3066\u3044\u308b",
                        "learner_answer": "\u3066\u3042\u308b",
                        "reference_answer": "\u3066\u3044\u308b",
                        "verdict": "incorrect",
                        "feedback": "\u533a\u5206\u8fdb\u884c\u4e2d\u548c\u7ed3\u679c\u72b6\u6001\u3002",
                        "corrected_answer": "\u3066\u3044\u308b",
                        "knowledge_tags": ["\u301c\u3066\u3044\u308b\u3068\u301c\u3066\u3042\u308b"],
                    }
                ],
            }

    user_id = create_user(database)
    service = HomeworkService(
        database=database,
        repository=HomeworkRepository(),
        ollama=IncorrectVisionOllama(),
        vision_model="fake-vision",
        insight_repository=KnowledgeInsightRepository(),
    )

    await service.analyze(user_id=user_id, message_id="msg-homework-insight", image_bytes=b"image")

    with database.session() as session:
        observation = session.scalar(select(KnowledgeObservation))
    assert observation is not None
    assert observation.source_type == "homework"
