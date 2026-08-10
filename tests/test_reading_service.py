from sqlalchemy import select

from tutor_agent.db import Quiz
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import QuizRepository, TutorRepository
from tutor_agent.services.quiz import QuizService


class FakeReadingOllama:
    model = "fake-model"

    async def chat_json(self, messages, schema):
        if "passage" in schema.get("properties", {}):
            return {
                "title": "ている阅读练习",
                "passage": "田中さんは図書館で日本語を勉強しています。",
                "questions": [
                    {
                        "question_type": "choice",
                        "question": "田中さんは何をしていますか。",
                        "options": ["寝ています", "勉強しています", "食べています", "働いています"],
                        "correct_answer": "B",
                        "accepted_answers": [],
                        "explanation": "本文中有勉強しています。",
                        "grading_rubric": "",
                    },
                    {
                        "question_type": "choice",
                        "question": "田中さんはどこにいますか。",
                        "options": ["学校", "会社", "図書館", "駅"],
                        "correct_answer": "C",
                        "accepted_answers": [],
                        "explanation": "本文中有図書館で。",
                        "grading_rubric": "",
                    },
                ],
            }
        raise AssertionError("The reading test should not request another structured schema.")


class FakeRetriever:
    async def retrieve(self, query):
        return [
            SearchResult(
                text="第 3 课：〜ている表示动作正在进行。",
                source_name="grammar.pdf",
                location="Page 15",
                score=0.9,
            )
        ]


def create_user(database):
    with database.session() as session:
        return TutorRepository().get_or_create_user(session, open_id="ou_reading").id


async def test_rag_reading_comprehension_creates_quiz_and_reuses_normal_grading(database):
    user_id = create_user(database)
    service = QuizService(
        database=database,
        repository=QuizRepository(),
        ollama=FakeReadingOllama(),
        retriever=FakeRetriever(),
    )

    reading_reply = await service.try_handle(user_id=user_id, text="/reading ている 2")
    grade_reply = await service.try_handle(user_id=user_id, text="/answer 1:B, 2:C")

    assert reading_reply is not None
    assert "阅读材料" in reading_reply.content
    assert "田中さんは図書館で日本語を勉強しています。" in reading_reply.content
    assert "grammar.pdf（第 3 课，Page 15）" in reading_reply.content
    assert grade_reply is not None
    assert "答对 2/2 题" in grade_reply.content

    with database.session() as session:
        quiz = session.scalar(select(Quiz))
    assert quiz is not None
    assert "阅读理解" in quiz.topic
