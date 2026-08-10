from sqlalchemy import select

from tutor_agent.db import KnowledgeState, Quiz, WrongQuestion, WrongQuestionReview
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import LearningRepository, QuizRepository, TutorRepository
from tutor_agent.services.ollama import OllamaError, OllamaStatus
from tutor_agent.services.quiz import QuizEnvelope, QuizService


class FakeQuizOllama:
    model = "fake-model"

    async def chat_json(self, messages, schema):
        return {
            "title": "te iru practice",
            "questions": [
                {
                    "question": "Choose the ongoing-action form.",
                    "options": ["A", "B", "C", "D"],
                    "correct_answer": "B",
                    "explanation": "Use te form plus iru for an ongoing action.",
                },
                {
                    "question": "Choose the correct answer for a state.",
                    "options": ["A", "B", "C", "D"],
                    "correct_answer": "C",
                    "explanation": "This expression describes a continuing state.",
                },
            ],
        }


class FakeRetriever:
    async def retrieve(self, query):
        return [
            SearchResult(
                text="te iru can express an ongoing action.",
                source_name="grammar.pdf",
                location="Page 10",
                score=0.9,
            )
        ]


class FakeOpenQuizOllama:
    model = "fake-model"

    async def chat_json(self, messages, schema):
        if "is_correct" in schema.get("properties", {}):
            return {
                "is_correct": True,
                "score": 90,
                "feedback": (
                    "\u8bed\u4e49\u6b63\u786e\uff0c\u8868\u8fbe\u53ef\u4ee5\u66f4\u81ea\u7136\u3002"
                ),
                "corrected_answer": "\u79c1\u306f\u5b66\u751f\u3067\u3059",
            }
        return {
            "title": "\u7ffb\u8bd1\u548c\u586b\u7a7a\u7ec3\u4e60",
            "questions": [
                {
                    "question_type": "translation",
                    "question": (
                        "\u628a\u201c\u6211\u662f\u5b66\u751f\u201d\u7ffb\u8bd1\u6210\u65e5\u8bed\u3002"
                    ),
                    "correct_answer": "\u79c1\u306f\u5b66\u751f\u3067\u3059",
                    "accepted_answers": ["\u79c1\u306f\u5b66\u751f\u3067\u3059"],
                    "explanation": "\u540d\u8bcd\u53e5\u4f7f\u7528\u3067\u3059\u3002",
                    "grading_rubric": (
                        "\u4fdd\u7559\u6211\u662f\u5b66\u751f\u7684\u542b\u4e49\u3002"
                    ),
                }
            ],
        }


class FakeUnavailableQuizOllama:
    model = "qwen3:4b"

    async def chat_json(self, messages, schema):
        raise OllamaError("connection failed")

    async def status(self):
        return OllamaStatus(available=False, model_available=False)


def create_user(database):
    repository = TutorRepository()
    with database.session() as session:
        return repository.get_or_create_user(session, open_id="ou_quiz").id


def build_quiz_service(database):
    return QuizService(
        database=database,
        repository=QuizRepository(),
        ollama=FakeQuizOllama(),
        retriever=FakeRetriever(),
    )


async def test_quiz_generation_and_grading_creates_wrong_question_and_learning_state(database):
    user_id = create_user(database)
    service = build_quiz_service(database)

    quiz_reply = await service.try_handle(user_id=user_id, text="/quiz te iru 2")
    grade_reply = await service.try_handle(user_id=user_id, text="/answer 1:B, 2:A")

    assert quiz_reply is not None
    assert "\u6d4b\u9a8c\uff1ate iru practice" in quiz_reply.content
    assert "\u53c2\u8003\u8d44\u6599" in quiz_reply.content
    assert "grammar.pdf" in quiz_reply.content
    assert grade_reply is not None
    assert "\u6d4b\u9a8c\u5b8c\u6210\uff1a\u7b54\u5bf9 1/2 \u9898" in grade_reply.content
    assert "\u53c2\u8003\u7b54\u6848\uff1aB. B" in grade_reply.content

    with database.session() as session:
        quiz = session.scalar(select(Quiz))
        wrong = session.scalar(select(WrongQuestion))
        state = session.scalar(select(KnowledgeState))

    assert quiz is not None and quiz.status == "completed"
    assert wrong is not None and wrong.correct_answer == "C"
    assert state is not None
    assert state.correct_count == 1
    assert state.incorrect_count == 1
    assert state.mastery_score == 0.5


async def test_quiz_requires_all_answers_and_shows_wrong_book(database):
    user_id = create_user(database)
    service = build_quiz_service(database)

    await service.try_handle(user_id=user_id, text="/quiz te iru 2")
    incomplete = await service.try_handle(user_id=user_id, text="/answer 1:B")
    await service.try_handle(user_id=user_id, text="/answer 1:A, 2:A")
    wrong_book = await service.try_handle(user_id=user_id, text="/wrong")

    assert incomplete is not None
    assert "\u7f3a\u5c11\u7b2c 2 \u9898" in incomplete.content
    assert wrong_book is not None
    assert "\u6700\u8fd1\u7684\u9519\u9898" in wrong_book.content
    assert "\u6b63\u786e\u7b54\u6848" in wrong_book.content


async def test_translation_question_uses_model_for_semantic_grading(database):
    user_id = create_user(database)
    service = QuizService(
        database=database,
        repository=QuizRepository(),
        ollama=FakeOpenQuizOllama(),
        retriever=None,
    )

    quiz_reply = await service.try_handle(
        user_id=user_id, text="/quiz \u5b58\u5728\u53e5 1 \u7ffb\u8bd1"
    )
    grade_reply = await service.try_handle(
        user_id=user_id, text="/answer 1:\u79c1\u306f\u5b66\u751f\u3060"
    )

    assert quiz_reply is not None
    assert "\u7ffb\u8bd1\u9898" in quiz_reply.content
    assert grade_reply is not None
    assert "\u7b54\u5bf9 1/1 \u9898" in grade_reply.content
    assert "90\u5206" in grade_reply.content


async def test_fill_blank_question_accepts_text_answers_and_records_wrong_answer(database):
    user_id = create_user(database)
    service = QuizService(
        database=database,
        repository=QuizRepository(),
        ollama=FakeOpenQuizOllama(),
        retriever=None,
    )

    await service.try_handle(user_id=user_id, text="/quiz \u3066\u3044\u308b 1 \u586b\u7a7a")
    incomplete = await service.try_handle(user_id=user_id, text="/answer 2:\u7b54\u6848")
    assert incomplete is not None
    assert "\u7f3a\u5c11\u7b2c 1 \u9898" in incomplete.content


def test_quiz_payload_normalizer_recovers_compact_model_field_variations():
    payload = {
        "name": "\u5047\u540d\u7ec3\u4e60",
        "questions": [
            {
                "type": "\u9009\u62e9\u9898",
                "prompt": "\u9009\u62e9\u6b63\u786e\u7b54\u6848\u3002",
                "options": ["\u3042", "\u3044", "\u3046", "\u3048"],
                "answer": "\u3044",
                "analysis": "\u6b63\u786e\u7b54\u6848\u662f\u3044\u3002",
            },
            {
                "type": "fill",
                "question": "\u79c1\u306f____\u3002",
                "answer": "\u5b66\u751f\u3067\u3059",
                "explanation": "\u540d\u8bcd\u53e5\u4f7f\u7528\u3067\u3059\u3002",
            },
        ],
    }

    normalized = QuizService._normalize_quiz_payload(payload)
    envelope = QuizEnvelope.model_validate(normalized)

    assert envelope.title == "\u5047\u540d\u7ec3\u4e60"
    assert envelope.questions[0].question_type == "choice"
    assert envelope.questions[0].correct_answer == "B"
    assert envelope.questions[1].question_type == "fill_blank"
    assert envelope.questions[1].accepted_answers == ["\u5b66\u751f\u3067\u3059"]


def test_quiz_request_parses_chinese_dao_count_question_type_and_difficulty():
    topic, count, question_mode, difficulty = QuizService._parse_quiz_request(
        "\u51fa\u9898 \u6709\u5173\u656c\u8bed\u7684\u4f7f\u7528 3\u9053\u9009\u62e9\u9898"
    )

    assert topic == "\u6709\u5173\u656c\u8bed\u7684\u4f7f\u7528"
    assert count == 3
    assert question_mode == "choice"
    assert difficulty == "adaptive"


def test_quiz_request_accepts_explicit_difficulty_and_adapts_to_low_mastery(database):
    user_id = create_user(database)
    service = build_quiz_service(database)
    with database.session() as session:
        LearningRepository().update_profile_field(
            session,
            user_id=user_id,
            field="current_level",
            value="JLPT N3",
        )
        QuizRepository().update_knowledge_state(
            session,
            user_id=user_id,
            tag="\u656c\u8bed",
            correct=False,
        )

    topic, count, question_mode, difficulty = QuizService._parse_quiz_request(
        "\u51fa\u9898 \u656c\u8bed 3\u9053\u9009\u62e9\u9898 \u56f0\u96be"
    )
    adaptive_difficulty, reason = service._resolve_difficulty(
        user_id=user_id,
        topic="\u656c\u8bed",
        requested="adaptive",
    )

    assert (topic, count, question_mode, difficulty) == ("\u656c\u8bed", 3, "choice", "advanced")
    assert adaptive_difficulty == "basic"
    assert "\u638c\u63e1\u5ea6" in reason


def test_quiz_source_label_includes_lesson_and_page_when_present():
    labels = QuizService._source_labels(
        [
            SearchResult(
                text="\u7b2c 12\u8bfe \u656c\u8bed\u7684\u57fa\u672c\u7528\u6cd5",
                source_name="japanese.pdf",
                location="Page 88",
                score=0.9,
            )
        ]
    )

    assert labels == ["japanese.pdf\uff08\u7b2c 12 \u8bfe\uff0cPage 88\uff09"]


async def test_quiz_generation_explains_when_ollama_is_unavailable(database):
    user_id = create_user(database)
    service = QuizService(
        database=database,
        repository=QuizRepository(),
        ollama=FakeUnavailableQuizOllama(),
        retriever=None,
    )

    reply = await service.try_handle(
        user_id=user_id,
        text="/quiz \u3066\u3044\u308b 3 \u586b\u7a7a",
    )

    assert reply is not None
    assert "Ollama" in reply.content
    assert "ollama serve" in reply.content


def test_quiz_display_hides_answers_and_cleans_repeated_option_labels():
    content = QuizService._format_quiz(
        title="\u7ec3\u4e60",
        questions=[
            {
                "question_type": "choice",
                "question": "\u9009\u62e9\u6b63\u786e\u53e5\u5b50\u3002",
                "options": [
                    "A) \u79c1\u306f\u52c9\u5f37\u3057\u307e\u3059\u3002",
                    "B. \u79c1\u306f\u52c9\u5f37\u3057\u3066\u3044\u307e\u3059\u3002",
                    "C. \u79c1\u306f\u52c9\u5f37\u3057\u307e\u3057\u305f\u3002",
                    "D. \u79c1\u306f\u52c9\u5f37\u3059\u308b\u3002",
                ],
                "correct_answer": "B",
                "accepted_answers": [],
                "explanation": "\u8bb2\u89e3",
                "grading_rubric": "",
            }
        ],
        source_names=[],
    )

    assert "A. \u79c1\u306f\u52c9\u5f37\u3057\u307e\u3059\u3002" in content
    assert "A. A." not in content
    assert "\n\u53c2\u8003\u7b54\u6848\uff1a" not in content
    assert "/answer 1:<\u9009\u9879>" in content


async def test_retry_wrong_questions_tracks_mastery_after_two_correct_answers(database):
    user_id = create_user(database)
    repository = QuizRepository()
    with database.session() as session:
        original = repository.create_quiz(
            session,
            quiz_id="original-quiz",
            user_id=user_id,
            topic="\u656c\u8bed",
            source_names=["grammar.pdf\uff08Page 20\uff09"],
            questions=[
                {
                    "question_type": "choice",
                    "question": "\u539f\u9519\u9898",
                    "options": ["A", "B", "C", "D"],
                    "correct_answer": "B",
                    "accepted_answers": [],
                    "explanation": "\u656c\u8bed\u8bb2\u89e3",
                    "grading_rubric": "",
                }
            ],
        )
        repository.complete_quiz(session, original)
        wrong = repository.record_wrong_question(
            session,
            quiz=original,
            question_index=1,
            question="\u539f\u9519\u9898",
            user_answer="A",
            correct_answer="B",
            explanation="\u656c\u8bed\u8bb2\u89e3",
        )

    service = build_quiz_service(database)
    retry_reply = await service.try_handle(user_id=user_id, text="\u518d\u7ec3\u9519\u9898 2\u9053")
    grade_reply = await service.try_handle(user_id=user_id, text="/answer 1:B, 2:C")
    weak_reply = await service.try_handle(user_id=user_id, text="\u6211\u7684\u8584\u5f31\u70b9")

    assert retry_reply is not None
    assert "\u9519\u9898\u5f3a\u5316\u7ec3\u4e60" in retry_reply.content
    assert grade_reply is not None and "\u7b54\u5bf9 2/2 \u9898" in grade_reply.content
    assert weak_reply is not None and "\u5f53\u524d\u8584\u5f31\u70b9" in weak_reply.content

    with database.session() as session:
        review = session.scalar(
            select(WrongQuestionReview).where(WrongQuestionReview.wrong_question_id == wrong.id)
        )

    assert review is not None
    assert review.error_category == "\u656c\u8bed\u8868\u8fbe"
    assert review.review_count == 2
    assert review.consecutive_correct == 2
    assert review.status == "mastered"
