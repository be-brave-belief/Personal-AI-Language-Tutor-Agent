from sqlalchemy import select

from tutor_agent.db import Quiz, QuizQualityReview
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import QuizRepository, TutorRepository
from tutor_agent.services.quiz import QuizQuestion, QuizService
from tutor_agent.services.quiz_quality import QuizQualityAgent


def test_quality_agent_approves_clear_choice_question():
    report = QuizQualityAgent().inspect(
        [
            QuizQuestion(
                question_type="choice",
                question="选择表示正在进行动作的句子。",
                options=["ている", "てある", "た", "ない"],
                correct_answer="A",
                explanation="ている可以表示动作正在进行。",
            )
        ],
        requested_count=1,
    )

    assert report.accepted
    assert report.score == 100
    assert report.issues == ()


def test_quality_agent_rejects_duplicate_options_and_answer_leakage():
    report = QuizQualityAgent().inspect(
        [
            QuizQuestion(
                question_type="choice",
                question="正确答案：选择 ている。",
                options=["ている", "ている", "てある", "た"],
                correct_answer="A",
                explanation="请区分进行中的动作和结果状态。",
            )
        ],
        requested_count=1,
    )

    codes = {issue.code for issue in report.issues}
    assert report.status == "rejected"
    assert {"duplicate_choice_option", "answer_leakage"} <= codes


class BadQuizOllama:
    model = "fake-model"

    async def chat_json(self, messages, schema):
        return {
            "title": "低质量测试",
            "questions": [
                {
                    "question_type": "choice",
                    "question": "选择正确答案。",
                    "options": ["A. ている", "B. ている", "C. てある", "D. た"],
                    "correct_answer": "A",
                    "explanation": "重复选项。",
                }
            ],
        }


class EmptyRetriever:
    async def retrieve(self, query):
        return [
            SearchResult(
                text="ている表示进行中的动作。",
                source_name="grammar.pdf",
                location="Page 1",
                score=0.9,
            )
        ]


def test_quiz_quality_gate_does_not_save_rejected_quiz(database):
    with database.session() as session:
        user_id = TutorRepository().get_or_create_user(
            session, open_id="ou_bad_quality"
        ).id
    service = QuizService(
        database=database,
        repository=QuizRepository(),
        ollama=BadQuizOllama(),
        retriever=EmptyRetriever(),
    )

    import asyncio

    reply = asyncio.run(service.try_handle(user_id=user_id, text="/quiz ている 1"))

    assert reply is not None
    assert "质检" in reply.content
    with database.session() as session:
        assert session.scalar(select(Quiz)) is None
        assert session.scalar(select(QuizQualityReview)) is None


class GoodQuizOllama:
    model = "fake-model"

    async def chat_json(self, messages, schema):
        return {
            "title": "quality-approved",
            "questions": [
                {
                    "question_type": "choice",
                    "question": "Choose the ongoing-action form.",
                    "options": ["A. ???", "B. ???", "C. ?", "D. ??"],
                    "correct_answer": "A",
                    "explanation": "??? can express an action in progress.",
                }
            ],
        }


def test_approved_quiz_persists_quality_review(database):
    with database.session() as session:
        user_id = TutorRepository().get_or_create_user(
            session, open_id="ou_good_quality"
        ).id
    service = QuizService(
        database=database,
        repository=QuizRepository(),
        ollama=GoodQuizOllama(),
        retriever=EmptyRetriever(),
    )

    import asyncio

    reply = asyncio.run(service.try_handle(user_id=user_id, text="/quiz ??? 1"))

    assert reply is not None
    assert "quality-approved" in reply.content
    with database.session() as session:
        quiz = session.scalar(select(Quiz))
        review = session.scalar(select(QuizQualityReview))
    assert quiz is not None
    assert review is not None
    assert review.score == 100
    assert review.status == "approved"
