from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, Field, ValidationError, model_validator

from tutor_agent.db import Database
from tutor_agent.rag.tags import format_source_label
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import KnowledgeInsightRepository, QuizRepository
from tutor_agent.services.ollama import OllamaClient, OllamaError
from tutor_agent.services.quiz_quality import QuizQualityAgent, QuizQualityReport

logger = logging.getLogger(__name__)

QUIZ_PREFIXES = ("/quiz", "\u51fa\u9898", "\u6d4b\u9a8c")
READING_PREFIXES = ("/reading", "\u9605\u8bfb\u7ec3\u4e60", "\u9605\u8bfb\u7406\u89e3")
ANSWER_PREFIXES = ("/answer", "\u63d0\u4ea4\u7b54\u6848")
WRONG_PREFIXES = ("/wrong", "\u9519\u9898")
RETRY_PREFIXES = ("/retry", "\u518d\u7ec3\u9519\u9898", "\u9519\u9898\u5f3a\u5316")
WEAK_POINT_COMMANDS = ("/weak", "\u6211\u7684\u8584\u5f31\u70b9", "\u8584\u5f31\u70b9")
COUNT_WITH_UNIT_PATTERN = re.compile(r"(\d{1,2})\s*(?:questions?|\u9898|\u9053)", re.IGNORECASE)
COUNT_PATTERN = re.compile(
    r"(?:^|\s)(\d{1,2})(?:\s*(?:questions?|\u9898|\u9053))?(?:\s|$)",
    re.IGNORECASE,
)
ANSWER_ENTRY_PATTERN = re.compile(
    r"(?:^|[\n;\uff1b]|\s*,\s*)\s*(\d+)\s*[.:\uff1a\u3001]\s*(.*?)(?=(?:[\n;\uff1b]|\s*,\s*)\s*\d+\s*[.:\uff1a\u3001]|$)",
    re.DOTALL,
)
QUESTION_TYPE_ALIASES = {
    "choice": "choice",
    "multiple choice": "choice",
    "\u9009\u62e9": "choice",
    "\u9009\u62e9\u9898": "choice",
    "fill": "fill_blank",
    "blank": "fill_blank",
    "cloze": "fill_blank",
    "\u586b\u7a7a": "fill_blank",
    "\u586b\u7a7a\u9898": "fill_blank",
    "translation": "translation",
    "translate": "translation",
    "\u7ffb\u8bd1": "translation",
    "\u7ffb\u8bd1\u9898": "translation",
    "sentence": "sentence",
    "make sentence": "sentence",
    "\u9020\u53e5": "sentence",
    "\u9020\u53e5\u9898": "sentence",
    "mixed": "mixed",
    "\u6df7\u5408": "mixed",
    "\u6df7\u5408\u9898": "mixed",
}
DIFFICULTY_ALIASES = {
    "\u7b80\u5355": "basic",
    "\u57fa\u7840": "basic",
    "easy": "basic",
    "basic": "basic",
    "\u9002\u4e2d": "medium",
    "\u4e2d\u7b49": "medium",
    "medium": "medium",
    "\u56f0\u96be": "advanced",
    "\u8fdb\u9636": "advanced",
    "hard": "advanced",
    "advanced": "advanced",
    "\u81ea\u9002\u5e94": "adaptive",
    "\u6839\u636e\u6211\u7684\u6c34\u5e73": "adaptive",
    "adaptive": "adaptive",
}
DIFFICULTY_LABELS = {
    "basic": "\u57fa\u7840",
    "medium": "\u9002\u4e2d",
    "advanced": "\u8fdb\u9636",
}
DIFFICULTY_GUIDANCE = {
    "basic": (
        "Use direct recognition and one knowledge point per question. "
        "Avoid distractors that require unintroduced grammar."
    ),
    "medium": (
        "Use short contexts that contrast two related grammar or vocabulary choices. "
        "Require application, not only memorization."
    ),
    "advanced": (
        "Use realistic multi-sentence contexts, subtle distractors, and production tasks. "
        "Test distinctions in register, nuance, or grammar constraints."
    ),
}
MODEL_QUESTION_TYPE_ALIASES = {
    **QUESTION_TYPE_ALIASES,
    "multiple_choice": "choice",
    "multiple-choice": "choice",
    "\u9009\u62e9\u9898": "choice",
    "\u586b\u7a7a\u9898": "fill_blank",
    "\u7ffb\u8bd1\u9898": "translation",
    "\u9020\u53e5\u9898": "sentence",
}
LESSON_PATTERN = re.compile(
    r"(?:\u7b2c\s*([0-9\uff10-\uff19\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341]+)\s*[\u8bfe\u8ab2]|lesson\s*([0-9]+))",
    re.IGNORECASE,
)
QUIZ_GENERATION_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question_type": {
                        "type": "string",
                        "enum": ["choice", "fill_blank", "translation", "sentence"],
                    },
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                    "correct_answer": {"type": "string"},
                    "accepted_answers": {"type": "array", "items": {"type": "string"}},
                    "explanation": {"type": "string"},
                    "grading_rubric": {"type": "string"},
                },
                "required": [
                    "question_type",
                    "question",
                    "options",
                    "correct_answer",
                    "accepted_answers",
                    "explanation",
                    "grading_rubric",
                ],
            },
        },
    },
    "required": ["title", "questions"],
}
READING_GENERATION_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "passage": {"type": "string"},
        "questions": QUIZ_GENERATION_SCHEMA["properties"]["questions"],
    },
    "required": ["title", "passage", "questions"],
}


class Searcher(Protocol):
    async def retrieve(self, query: str) -> list[SearchResult]: ...


class QuizQuestion(BaseModel):
    question_type: Literal["choice", "fill_blank", "translation", "sentence"] = "choice"
    question: str = Field(min_length=1)
    options: list[str] = Field(default_factory=list)
    correct_answer: str = Field(min_length=1)
    accepted_answers: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1)
    grading_rubric: str = ""

    @model_validator(mode="after")
    def validate_question_shape(self) -> QuizQuestion:
        if self.question_type == "choice":
            if len(self.options) != 4:
                raise ValueError("choice questions need exactly four options")
            normalized = self.correct_answer.upper().strip()
            if normalized not in {"A", "B", "C", "D"}:
                raise ValueError("choice correct_answer must be A, B, C, or D")
            self.correct_answer = normalized
            return self
        if self.options:
            raise ValueError("open questions must not include options")
        if not self.accepted_answers:
            self.accepted_answers = [self.correct_answer]
        if self.correct_answer not in self.accepted_answers:
            self.accepted_answers.insert(0, self.correct_answer)
        if not self.grading_rubric:
            self.grading_rubric = (
                "Check whether the learner preserves the target meaning and grammar."
            )
        return self


class QuizEnvelope(BaseModel):
    title: str = Field(min_length=1)
    questions: list[QuizQuestion] = Field(min_length=1, max_length=10)


class ReadingEnvelope(BaseModel):
    title: str = Field(min_length=1)
    passage: str = Field(min_length=20)
    questions: list[QuizQuestion] = Field(min_length=1, max_length=6)


class OpenAnswerGrade(BaseModel):
    is_correct: bool
    score: int = Field(ge=0, le=100)
    feedback: str = Field(min_length=1)
    corrected_answer: str | None = None


@dataclass(frozen=True)
class QuizReply:
    content: str


class QuizService:
    def __init__(
        self,
        *,
        database: Database,
        repository: QuizRepository,
        ollama: OllamaClient,
        retriever: Searcher | None,
        insight_repository: KnowledgeInsightRepository | None = None,
        quality_agent: QuizQualityAgent | None = None,
    ) -> None:
        self.database = database
        self.repository = repository
        self.ollama = ollama
        self.retriever = retriever
        self.insight_repository = insight_repository
        self.quality_agent = quality_agent or QuizQualityAgent()

    async def try_handle(self, *, user_id: int, text: str) -> QuizReply | None:
        normalized = text.strip()
        if self._starts_with(normalized, READING_PREFIXES):
            return await self._create_reading_quiz(user_id=user_id, text=normalized)
        if self._starts_with(normalized, QUIZ_PREFIXES):
            return await self._create_quiz(user_id=user_id, text=normalized)
        if self._starts_with(normalized, ANSWER_PREFIXES):
            return await self._grade_quiz(user_id=user_id, text=normalized)
        if self._starts_with(normalized, RETRY_PREFIXES):
            return await self._create_retry_quiz(user_id=user_id, text=normalized)
        if self._starts_with(normalized, WRONG_PREFIXES):
            return self._show_wrong_questions(user_id=user_id)
        if normalized.lower() in {command.lower() for command in WEAK_POINT_COMMANDS}:
            return self._show_weak_points(user_id=user_id)
        return None

    @staticmethod
    def _starts_with(text: str, prefixes: tuple[str, ...]) -> bool:
        lowered = text.lower()
        return any(lowered.startswith(prefix.lower()) for prefix in prefixes)

    @staticmethod
    def _quality_issue_payload(report: QuizQualityReport) -> list[dict[str, str]]:
        return [
            {"code": issue.code, "message": issue.message, "severity": issue.severity}
            for issue in report.issues
        ]

    @staticmethod
    def _quality_failure(report: QuizQualityReport) -> QuizReply:
        lines = [
            "\u672c\u6b21\u9898\u76ee\u672a\u901a\u8fc7\u8d28\u68c0\uff0c\u672a\u4fdd\u5b58\u4e3a\u6d4b\u9a8c\u3002",
            f"\u8d28\u91cf\u5206\uff1a{report.score}/100",
        ]
        for index, issue in enumerate(report.issues[:3], start=1):
            lines.append(f"{index}. {issue.message}")
        lines.append(
            "\u8bf7\u91cd\u8bd5\u51fa\u9898\uff0c\u7cfb\u7edf\u4f1a\u91cd\u65b0\u8fdb\u884c\u8d28\u91cf\u68c0\u67e5\u3002"
        )
        return QuizReply(content="\n".join(lines))

    async def _create_quiz(self, *, user_id: int, text: str) -> QuizReply:
        topic, count, question_mode, requested_difficulty = self._parse_quiz_request(text)
        difficulty, difficulty_reason = self._resolve_difficulty(
            user_id=user_id,
            topic=topic,
            requested=requested_difficulty,
        )
        references = await self.retriever.retrieve(topic) if self.retriever is not None else []
        source_names = self._source_labels(references)
        excerpts = "\n\n".join(
            f"Source: {item.source_name} ({item.location})\nExcerpt: {item.text}"
            for item in references
        )
        prompt = [
            {
                "role": "system",
                "content": (
                    "Create a language-learning quiz. Return JSON only. "
                    "Supported question_type values are choice, fill_blank, translation, "
                    "and sentence. "
                    "Choice questions need exactly four concise options and an A-D correct_answer. "
                    "Fill_blank, translation, and sentence questions must have no options, "
                    "a canonical "
                    "correct_answer, accepted_answers, and a concise grading_rubric. "
                    "Use Chinese for explanations unless the topic requires another language. "
                    "Do not use Markdown. Do not include answers inside question text. "
                    "Return every required JSON field for every question, including empty arrays "
                    "or an empty string when a field is not needed."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Topic: {topic}\nRequested question count: {count}\n"
                    f"Requested question mode: {question_mode}\n\n"
                    f"Difficulty: {difficulty}\n"
                    f"Difficulty guidance: {DIFFICULTY_GUIDANCE[difficulty]}\n\n"
                    "Study-material excerpts:\n"
                    f"{excerpts or 'No matching local excerpts were found.'}\n\n"
                    "Create questions grounded in the excerpts when they are available. "
                    "For mixed mode, distribute question types sensibly. "
                    "For fill_blank, use one clear blank such as ____ in the question. "
                    "For translation and sentence, include the exact target grammar in the rubric."
                    " Every question must have exactly one unambiguous best answer. "
                    "Use precise grammar terminology: do not describe an appearance or inference "
                    "expression as a tense."
                ),
            },
        ]
        try:
            payload = await self.ollama.chat_json(prompt, QUIZ_GENERATION_SCHEMA)
            quiz = QuizEnvelope.model_validate(self._normalize_quiz_payload(payload))
        except (OllamaError, ValidationError) as exc:
            logger.warning("quiz_generation_failed", exc_info=exc)
            status = await self.ollama.status()
            if not status.available:
                return QuizReply(
                    content=(
                        "无法连接本地 Ollama，测验无法生成。请启动 Ollama 后再试：ollama serve。"
                    )
                )
            if not status.model_available:
                return QuizReply(
                    content=(
                        f"本地模型 {self.ollama.model} 尚未安装。"
                        f"请执行：ollama pull {self.ollama.model}。"
                    )
                )
            return QuizReply(
                content=(
                    "本地模型返回的测验结构不完整，已记录诊断日志。"
                    "请重试；如果仍失败，可先发送“出题 ている 3 选择”测试基础选择题。"
                )
            )

        if len(quiz.questions) < count:
            return QuizReply(content="模型返回的题目数量不足，请重新发送 /quiz。")
        selected_questions = quiz.questions[:count]
        quality = self.quality_agent.inspect(selected_questions, requested_count=count)
        if not quality.accepted:
            return self._quality_failure(quality)
        questions = [question.model_dump() for question in selected_questions]
        quiz_id = str(uuid.uuid4())
        with self.database.session() as session:
            self.repository.create_quiz(
                session,
                quiz_id=quiz_id,
                user_id=user_id,
                topic=topic,
                source_names=source_names,
                questions=questions,
            )
            self.repository.create_quality_review(
                session,
                quiz_id=quiz_id,
                user_id=user_id,
                score=quality.score,
                status=quality.status,
                issues=self._quality_issue_payload(quality),
            )
        return QuizReply(
            content=self._format_quiz(
                title=quiz.title,
                questions=questions,
                source_names=source_names,
                difficulty_label=(
                    f"{DIFFICULTY_LABELS[difficulty]}\uff08{difficulty_reason}\uff09"
                ),
                quality_score=quality.score,
            )
        )

    async def _create_reading_quiz(self, *, user_id: int, text: str) -> QuizReply:
        remainder = self._value_after_prefix(text, READING_PREFIXES)
        topic, count, _, requested_difficulty = self._parse_quiz_request(f"/quiz {remainder}")
        count = min(count, 5)
        difficulty, difficulty_reason = self._resolve_difficulty(
            user_id=user_id,
            topic=topic,
            requested=requested_difficulty,
        )
        references = await self.retriever.retrieve(topic) if self.retriever is not None else []
        if not references:
            return QuizReply(
                content=(
                    "本地 RAG 知识库中没有检索到与该主题足够相关的阅读材料。"
                    "请换一个教材中的知识点，或先导入相关资料。"
                )
            )
        source_names = self._source_labels(references)
        excerpts = "\n\n".join(
            f"Source: {item.source_name} ({item.location})\nExcerpt: {item.text}"
            for item in references
        )
        prompt = [
            {
                "role": "system",
                "content": (
                    "Create a Japanese reading-comprehension exercise grounded only in "
                    "the supplied study excerpts. Return JSON only. The passage must be "
                    "an original short passage that practices the supplied grammar or "
                    "vocabulary, not a copied textbook passage. "
                    "Create unambiguous multiple-choice or fill_blank questions. Use Chinese for "
                    "explanations. For every choice question, correct_answer must be exactly A, B, "
                    "C, or D; accepted_answers must be empty; and exactly one option may "
                    "be correct. "
                    "Do not reveal answers in the passage or question wording."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Topic: {topic}\nQuestion count: {count}\n"
                    f"Difficulty: {difficulty}\n"
                    f"Difficulty guidance: {DIFFICULTY_GUIDANCE[difficulty]}\n\n"
                    f"Study excerpts:\n{excerpts}"
                ),
            },
        ]
        try:
            payload = await self.ollama.chat_json(prompt, READING_GENERATION_SCHEMA)
            reading = ReadingEnvelope.model_validate(
                self._normalize_quiz_payload(payload, include_passage=True)
            )
        except (OllamaError, ValidationError) as exc:
            logger.warning("reading_quiz_generation_failed", exc_info=exc)
            return QuizReply(content="暂时无法生成阅读理解，请确认 Ollama 正在运行后重试。")
        if len(reading.questions) < count:
            return QuizReply(content="阅读理解题目数量不足，请重新生成。")

        selected_questions = reading.questions[:count]
        quality = self.quality_agent.inspect(selected_questions, requested_count=count)
        if not quality.accepted:
            return self._quality_failure(quality)
        questions = [question.model_dump() for question in selected_questions]
        for question in questions:
            question["reading_title"] = reading.title
            question["reading_passage"] = reading.passage

        quiz_id = str(uuid.uuid4())
        with self.database.session() as session:
            self.repository.create_quiz(
                session,
                quiz_id=quiz_id,
                user_id=user_id,
                topic=f"阅读理解：{topic}",
                source_names=source_names,
                questions=questions,
            )
            self.repository.create_quality_review(
                session,
                quiz_id=quiz_id,
                user_id=user_id,
                score=quality.score,
                status=quality.status,
                issues=self._quality_issue_payload(quality),
            )
        return QuizReply(
            content=self._format_quiz(
                title=reading.title,
                questions=questions,
                source_names=source_names,
                quality_score=quality.score,
                difficulty_label=f"{DIFFICULTY_LABELS[difficulty]}（{difficulty_reason}）",
            )
        )

    async def _create_retry_quiz(self, *, user_id: int, text: str) -> QuizReply:
        count = self._parse_retry_count(text)
        with self.database.session() as session:
            targets = list(
                self.repository.retryable_wrong_questions(session, user_id=user_id, limit=count)
            )
        if not targets:
            return QuizReply(
                content=(
                    "\u5f53\u524d\u6ca1\u6709\u9700\u8981\u5f3a\u5316\u7684\u9519\u9898\u3002"
                    "\u5148\u5b8c\u6210\u4e00\u7ec4\u6d4b\u9a8c\uff0c\u6216\u53d1\u9001\u201c\u6211\u7684\u8584\u5f31\u70b9\u201d\u67e5\u770b\u5b66\u4e60\u72b6\u6001\u3002"
                )
            )

        topics = list(dict.fromkeys(item.topic for item, _ in targets))
        topic = "\u3001".join(topics)
        references = await self.retriever.retrieve(topic) if self.retriever is not None else []
        source_names = self._source_labels(references)
        if not source_names:
            for item, _ in targets:
                for source in json.loads(item.source_names_json):
                    if source not in source_names:
                        source_names.append(str(source))

        mistake_context = "\n\n".join(
            (
                f"Topic: {item.topic}\nOriginal question: {item.question}\n"
                f"Learner's previous answer: {item.user_answer}\n"
                f"Reference: {item.correct_answer}\nExplanation: {item.explanation}"
            )
            for item, _ in targets
        )
        excerpts = "\n\n".join(
            f"Source: {item.source_name} ({item.location})\nExcerpt: {item.text}"
            for item in references
        )
        prompt = [
            {
                "role": "system",
                "content": (
                    "Create a fresh language-learning remediation quiz. Return JSON only. "
                    "Use choice, fill_blank, translation, or sentence question_type values. "
                    "Do not repeat an original question verbatim. Test the same weak "
                    "knowledge point from a different angle. Choice questions need exactly "
                    "four options and an A-D correct_answer. Open questions need no options, "
                    "accepted_answers, and a rubric. "
                    "Return every JSON field for every question. Use Chinese for explanations."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Weak topics: {topic}\nRequested question count: {count}\n\n"
                    f"Previous mistakes:\n{mistake_context}\n\n"
                    f"Study-material excerpts:\n{excerpts or 'No matching local excerpts found.'}"
                ),
            },
        ]
        try:
            payload = await self.ollama.chat_json(prompt, QUIZ_GENERATION_SCHEMA)
            generated = QuizEnvelope.model_validate(self._normalize_quiz_payload(payload))
        except (OllamaError, ValidationError) as exc:
            logger.warning("retry_quiz_generation_failed", exc_info=exc)
            return QuizReply(
                content="\u6682\u65f6\u65e0\u6cd5\u751f\u6210\u9519\u9898\u5f3a\u5316\u7ec3\u4e60\uff0c\u8bf7\u7a0d\u540e\u91cd\u8bd5\u3002"
            )
        if len(generated.questions) < count:
            return QuizReply(
                content="\u9519\u9898\u5f3a\u5316\u9898\u76ee\u6570\u91cf\u4e0d\u8db3\uff0c\u8bf7\u91cd\u8bd5\u3002"
            )

        selected_questions = generated.questions[:count]
        quality = self.quality_agent.inspect(selected_questions, requested_count=count)
        if not quality.accepted:
            return self._quality_failure(quality)
        questions = [question.model_dump() for question in selected_questions]
        for index, question in enumerate(questions):
            wrong_question, _ = targets[index % len(targets)]
            question["retry_wrong_question_id"] = wrong_question.id
            question["retry_error_category"] = self._error_category(wrong_question)

        quiz_id = str(uuid.uuid4())
        quiz_topic = f"\u9519\u9898\u5f3a\u5316\uff1a{topic}"
        with self.database.session() as session:
            self.repository.create_quiz(
                session,
                quiz_id=quiz_id,
                user_id=user_id,
                topic=quiz_topic,
                source_names=source_names,
                questions=questions,
            )
            self.repository.create_quality_review(
                session,
                quiz_id=quiz_id,
                user_id=user_id,
                score=quality.score,
                status=quality.status,
                issues=self._quality_issue_payload(quality),
            )
        return QuizReply(
            content=(
                f"\u9519\u9898\u5f3a\u5316\u7ec3\u4e60\uff1a\u9488\u5bf9 {topic}\n"
                "\u8fd9\u4e9b\u662f\u4e0e\u539f\u9519\u9898\u77e5\u8bc6\u70b9\u76f8\u540c\u3001"
                "\u4f46\u9898\u5e72\u4e0d\u540c\u7684\u65b0\u9898\u3002\n\n"
                + self._format_quiz(
                    title=generated.title,
                    questions=questions,
                    source_names=source_names,
                    quality_score=quality.score,
                )
            )
        )

    async def _grade_quiz(self, *, user_id: int, text: str) -> QuizReply:
        answers = self._parse_answers(text)
        if not answers:
            return QuizReply(
                content=(
                    "\u8bf7\u4f7f\u7528\uff1a/answer 1:B, 2:\u3057\u3066\u3044\u307e\u3059\u3002"
                    "\u5f00\u653e\u9898\u5efa\u8bae\u6bcf\u9898\u4e00\u884c\u63d0\u4ea4\u3002"
                )
            )

        with self.database.session() as session:
            quiz = self.repository.get_active_quiz(session, user_id=user_id)
            if quiz is None:
                return QuizReply(
                    content="\u5f53\u524d\u6ca1\u6709\u8fdb\u884c\u4e2d\u7684\u6d4b\u9a8c\u3002"
                )
            questions = json.loads(quiz.questions_json)
        required = set(range(1, len(questions) + 1))
        missing = sorted(required - set(answers))
        if missing:
            missing_text = ", ".join(str(index) for index in missing)
            return QuizReply(
                content=(
                    f"\u8bf7\u63d0\u4ea4\u6240\u6709\u7b54\u6848\uff0c"
                    f"\u7f3a\u5c11\u7b2c {missing_text} \u9898\u3002"
                )
            )

        graded = []
        for index, question in enumerate(questions, start=1):
            user_answer = answers[index]
            grade = await self._grade_answer(question=question, user_answer=user_answer)
            graded.append((index, question, user_answer, grade))

        with self.database.session() as session:
            quiz = self.repository.get_active_quiz(session, user_id=user_id)
            if quiz is None:
                return QuizReply(
                    content="\u6d4b\u9a8c\u5df2\u7ed3\u675f\uff0c\u8bf7\u91cd\u65b0\u51fa\u9898\u3002"
                )

            lines = []
            correct_count = 0
            for index, question, user_answer, grade in graded:
                correct_answer = str(question["correct_answer"])
                is_correct = grade.is_correct
                reference_answer = self._format_reference_answer(question)
                retry_wrong_question_id = question.get("retry_wrong_question_id")
                wrong_question_id: int | None = (
                    int(retry_wrong_question_id) if retry_wrong_question_id is not None else None
                )
                if is_correct:
                    correct_count += 1
                    feedback = grade.feedback
                    lines.append(
                        f"{index}. \u6b63\u786e\uff08{grade.score}\u5206\uff09\uff1a{feedback}"
                        f"\n   \u53c2\u8003\u7b54\u6848\uff1a{reference_answer}"
                    )
                else:
                    feedback = grade.feedback
                    lines.append(
                        f"{index}. \u9700\u6539\u8fdb\uff08{grade.score}\u5206\uff09\uff1a"
                        f"{feedback}\n   \u53c2\u8003\u7b54\u6848\uff1a{reference_answer}"
                    )
                    if self.insight_repository is not None:
                        self.insight_repository.record_observation(
                            session,
                            user_id=user_id,
                            knowledge_tag=quiz.topic,
                            source_type="quiz",
                            error_category="incorrect_answer",
                            detail=str(question["question"])[:1000],
                            affects_mastery=False,
                        )
                    if wrong_question_id is None:
                        wrong = self.repository.record_wrong_question(
                            session,
                            quiz=quiz,
                            question_index=index,
                            question=str(question["question"]),
                            user_answer=user_answer,
                            correct_answer=correct_answer,
                            explanation=str(question["explanation"]),
                        )
                        wrong_question_id = wrong.id

                attempt = self.repository.record_attempt(
                    session,
                    quiz=quiz,
                    question_index=index,
                    question=str(question["question"]),
                    user_answer=user_answer,
                    correct_answer=correct_answer,
                    is_correct=is_correct,
                    feedback=feedback,
                )
                self.repository.update_knowledge_state(
                    session,
                    user_id=user_id,
                    tag=quiz.topic,
                    correct=is_correct,
                )
                if retry_wrong_question_id is not None:
                    self.repository.record_wrong_question_retry(
                        session,
                        wrong_question_id=int(retry_wrong_question_id),
                        user_id=user_id,
                        correct=is_correct,
                        error_category=str(question.get("retry_error_category") or quiz.topic),
                    )

                if self.insight_repository is not None and wrong_question_id is not None:
                    if is_correct and retry_wrong_question_id is not None:
                        self.insight_repository.resolve_error_events(
                            session,
                            user_id=user_id,
                            source_type="wrong_question",
                            source_id=wrong_question_id,
                            knowledge_tag=quiz.topic,
                        )
                    elif not is_correct:
                        event_source_id = (
                            f"{wrong_question_id}:retry:{attempt.id}"
                            if retry_wrong_question_id is not None
                            else str(wrong_question_id)
                        )
                        self.insight_repository.record_error_event(
                            session,
                            user_id=user_id,
                            knowledge_tag=quiz.topic,
                            source_type="wrong_question",
                            source_id=event_source_id,
                            error_category="incorrect_answer",
                            original_text=str(question["question"]),
                            corrected_text=reference_answer,
                            explanation=feedback,
                        )

            self.repository.complete_quiz(session, quiz)

        return QuizReply(
            content=(
                f"\u6d4b\u9a8c\u5b8c\u6210\uff1a\u7b54\u5bf9 "
                f"{correct_count}/{len(questions)} \u9898\u3002\n\n"
                + "\n".join(lines)
                + (
                    "\n\n\u9700\u6539\u8fdb\u7684\u9898\u76ee\u5df2\u4fdd\u5b58\u5230"
                    "\u672c\u5730\u9519\u9898\u672c\u3002"
                )
            )
        )

    def _show_wrong_questions(self, *, user_id: int) -> QuizReply:
        with self.database.session() as session:
            items = self.repository.list_wrong_questions(session, user_id=user_id)
        if not items:
            return QuizReply(content="你的本地错题本目前是空的。")
        lines = ["最近的错题："]
        for item in items:
            lines.extend(
                [
                    f"\n主题：{item.topic}",
                    f"题目：{item.question}",
                    f"你的答案：{item.user_answer}；正确答案：{item.correct_answer}",
                    f"解释：{item.explanation}",
                ]
            )
        return QuizReply(content="\n".join(lines))

    def _show_weak_points(self, *, user_id: int) -> QuizReply:
        with self.database.session() as session:
            states = self.repository.weak_points(session, user_id=user_id, limit=5)
            wrong_topics = self.repository.wrong_topic_counts(session, user_id=user_id, limit=5)
            retryable = self.repository.retryable_wrong_questions(
                session, user_id=user_id, limit=50
            )
        if not states and not wrong_topics:
            return QuizReply(
                content="\u6682\u65f6\u8fd8\u6ca1\u6709\u8db3\u591f\u7684\u6d4b\u9a8c\u6570\u636e\u6765\u5206\u6790\u8584\u5f31\u70b9\u3002"
            )
        lines = ["\u5f53\u524d\u8584\u5f31\u70b9\uff1a"]
        for index, state in enumerate(states, start=1):
            total = state.correct_count + state.incorrect_count
            lines.append(
                f"{index}. {state.knowledge_tag}\uff1a\u638c\u63e1\u5ea6 {state.mastery_score:.0%}"
                f"\uff08\u7b54\u5bf9 {state.correct_count}/{total}\uff09"
            )
        if wrong_topics:
            lines.append("\n\u9519\u9898\u8f83\u591a\u7684\u4e3b\u9898\uff1a")
            lines.extend(f"- {topic}\uff1a{count} \u9053" for topic, count in wrong_topics)
        lines.append(f"\n\u672a\u638c\u63e1\u7684\u9519\u9898\uff1a{len(retryable)} \u9053\u3002")
        lines.append(
            "\u53d1\u9001\u201c\u518d\u7ec3\u9519\u9898 3\u9053\u201d"
            "\u5f00\u59cb\u9488\u5bf9\u6027\u5f3a\u5316\u7ec3\u4e60\u3002"
        )
        return QuizReply(content="\n".join(lines))

    @staticmethod
    def _parse_quiz_request(text: str) -> tuple[str, int, str, str]:
        remainder = text
        for prefix in QUIZ_PREFIXES:
            if remainder.lower().startswith(prefix.lower()):
                remainder = remainder[len(prefix) :].strip(" :\uff1a")
                break
        question_mode = "choice"
        lowered = remainder.lower()
        for alias, mode in sorted(QUESTION_TYPE_ALIASES.items(), key=lambda item: -len(item[0])):
            if alias in lowered:
                question_mode = mode
                remainder = re.sub(re.escape(alias), " ", remainder, flags=re.IGNORECASE)
                break
        requested_difficulty = "adaptive"
        lowered = remainder.lower()
        for alias, difficulty in sorted(DIFFICULTY_ALIASES.items(), key=lambda item: -len(item[0])):
            if alias in lowered:
                requested_difficulty = difficulty
                remainder = re.sub(re.escape(alias), " ", remainder, flags=re.IGNORECASE)
                break
        unit_match = COUNT_WITH_UNIT_PATTERN.search(remainder)
        match = unit_match or COUNT_PATTERN.search(remainder)
        count = min(max(int(match.group(1)), 1), 10) if match else 5
        count_pattern = COUNT_WITH_UNIT_PATTERN if unit_match else COUNT_PATTERN
        topic = count_pattern.sub(" ", remainder, count=1).strip(" ,;\uff0c\uff1b")
        return topic or "current language-study topic", count, question_mode, requested_difficulty

    @staticmethod
    def _value_after_prefix(text: str, prefixes: tuple[str, ...]) -> str:
        lowered = text.lower()
        for prefix in prefixes:
            if lowered.startswith(prefix.lower()):
                return text[len(prefix) :].strip(" :\uff1a")
        return ""

    def _resolve_difficulty(self, *, user_id: int, topic: str, requested: str) -> tuple[str, str]:
        if requested != "adaptive":
            return requested, "\u6309\u4f60\u6307\u5b9a\u7684\u96be\u5ea6"
        with self.database.session() as session:
            current_level, mastery = self.repository.difficulty_context(
                session, user_id=user_id, topic=topic
            )
        if mastery is not None:
            if mastery < 0.55:
                return "basic", f"\u8be5\u77e5\u8bc6\u70b9\u638c\u63e1\u5ea6 {mastery:.0%}"
            if mastery < 0.8:
                return "medium", f"\u8be5\u77e5\u8bc6\u70b9\u638c\u63e1\u5ea6 {mastery:.0%}"
            return "advanced", f"\u8be5\u77e5\u8bc6\u70b9\u638c\u63e1\u5ea6 {mastery:.0%}"

        level = (current_level or "").upper()
        if any(token in level for token in ("N5", "N4", "\u521d\u7ea7", "BEGINNER")):
            return "basic", "\u6839\u636e\u5f53\u524d\u5b66\u4e60\u6c34\u5e73"
        if any(token in level for token in ("N1", "N2", "\u9ad8\u7ea7", "ADVANCED")):
            return "advanced", "\u6839\u636e\u5f53\u524d\u5b66\u4e60\u6c34\u5e73"
        return "medium", "\u6839\u636e\u5f53\u524d\u5b66\u4e60\u6c34\u5e73"

    @staticmethod
    def _parse_retry_count(text: str) -> int:
        match = COUNT_WITH_UNIT_PATTERN.search(text) or COUNT_PATTERN.search(text)
        return min(max(int(match.group(1)), 1), 5) if match else 3

    @staticmethod
    def _error_category(item) -> str:
        text = f"{item.topic}\n{item.question}\n{item.explanation}"
        categories = (
            ("\u656c\u8bed", "\u656c\u8bed\u8868\u8fbe"),
            ("\u52a9\u8bcd", "\u52a9\u8bcd\u4f7f\u7528"),
            ("\u6d3b\u7528", "\u52a8\u8bcd\u6d3b\u7528"),
            ("\u3066\u3044\u308b", "\u3066\u3044\u308b\u7528\u6cd5"),
            ("\u65f6\u6001", "\u65f6\u6001\u8868\u8fbe"),
            ("\u8bcd\u6c47", "\u8bcd\u6c47\u542b\u4e49"),
        )
        for keyword, category in categories:
            if keyword in text:
                return category
        return item.topic or "\u77e5\u8bc6\u70b9\u5de9\u56fa"

    @staticmethod
    def _parse_answers(text: str) -> dict[int, str]:
        payload = text
        for prefix in ANSWER_PREFIXES:
            if payload.lower().startswith(prefix.lower()):
                payload = payload[len(prefix) :]
                break
        return {
            int(number): answer.strip()
            for number, answer in ANSWER_ENTRY_PATTERN.findall(payload)
            if answer.strip()
        }

    async def _grade_answer(
        self, *, question: dict[str, object], user_answer: str
    ) -> OpenAnswerGrade:
        question_type = str(question.get("question_type", "choice"))
        correct_answer = str(question["correct_answer"])
        if question_type == "choice":
            selected = user_answer.upper().strip()
            is_correct = selected == correct_answer.upper().strip()
            feedback = str(question["explanation"])
            return OpenAnswerGrade(
                is_correct=is_correct,
                score=100 if is_correct else 0,
                feedback=feedback,
            )

        accepted_answers = [
            self._normalize_open_answer(str(answer))
            for answer in question.get("accepted_answers", [correct_answer])
        ]
        if self._normalize_open_answer(user_answer) in accepted_answers:
            return OpenAnswerGrade(
                is_correct=True,
                score=100,
                feedback=str(question["explanation"]),
            )

        prompt = [
            {
                "role": "system",
                "content": (
                    "Return JSON only. Grade a learner's language answer conservatively. "
                    "Assess meaning, required grammar, and naturalness against the reference. "
                    "Do not credit an answer that changes the required meaning. "
                    "Use Chinese for feedback. Give one concise corrected_answer when useful."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question type: {question_type}\nQuestion: {question['question']}\n"
                    f"Reference answer: {correct_answer}\n"
                    f"Other acceptable answers: {question.get('accepted_answers', [])}\n"
                    f"Rubric: {question.get('grading_rubric', '')}\n"
                    f"Explanation: {question['explanation']}\n"
                    f"Learner answer: {user_answer}"
                ),
            },
        ]
        try:
            payload = await self.ollama.chat_json(prompt, OpenAnswerGrade.model_json_schema())
            return OpenAnswerGrade.model_validate(payload)
        except (OllamaError, ValidationError):
            return OpenAnswerGrade(
                is_correct=False,
                score=0,
                feedback=(
                    "\u672a\u80fd\u5b8c\u6210\u8bed\u4e49\u81ea\u52a8\u8bc4\u5206\uff0c"
                    "\u8bf7\u5bf9\u7167\u53c2\u8003\u7b54\u6848\u68c0\u67e5\u3002"
                ),
                corrected_answer=correct_answer,
            )

    @staticmethod
    def _normalize_open_answer(answer: str) -> str:
        return re.sub(r"[\s\u3000\u3002\uff01\uff1f!?.,\uff0c\uff1b;]", "", answer).casefold()

    @staticmethod
    def _format_reference_answer(question: dict[str, object]) -> str:
        correct_answer = str(question["correct_answer"])
        if question.get("question_type", "choice") != "choice":
            return correct_answer
        option_index = ord(correct_answer.upper()) - ord("A")
        options = question.get("options", [])
        if isinstance(options, list) and 0 <= option_index < len(options):
            option = QuizService._clean_choice_option(str(options[option_index]))
            return f"{correct_answer.upper()}. {option}"
        return correct_answer.upper()

    @staticmethod
    def _normalize_quiz_payload(
        payload: dict[str, object], *, include_passage: bool = False
    ) -> dict[str, object]:
        """Tolerate small field-name variations from compact local models."""
        raw_questions = payload.get("questions")
        if not isinstance(raw_questions, list):
            return payload

        questions: list[dict[str, object]] = []
        for raw_question in raw_questions:
            if not isinstance(raw_question, dict):
                continue
            question_type_raw = str(
                raw_question.get("question_type")
                or raw_question.get("type")
                or raw_question.get("questionType")
                or ""
            ).strip()
            question_type = MODEL_QUESTION_TYPE_ALIASES.get(
                question_type_raw.lower(), question_type_raw.lower()
            )
            raw_options = raw_question.get("options") or []
            options = (
                [str(option) for option in raw_options] if isinstance(raw_options, list) else []
            )
            question_text = str(
                raw_question.get("question") or raw_question.get("prompt") or ""
            ).strip()
            if not question_type:
                question_type = "choice" if options else "fill_blank"
            if question_type != "choice" and options:
                # Compact local models sometimes label a four-option item as fill_blank.
                # The presence of options is more reliable for rendering and grading.
                question_type = "choice"
            correct_answer = str(
                raw_question.get("correct_answer")
                or raw_question.get("answer")
                or raw_question.get("correct")
                or ""
            ).strip()
            if question_type == "choice" and correct_answer.upper() not in {"A", "B", "C", "D"}:
                if correct_answer.isdigit() and 1 <= int(correct_answer) <= len(options):
                    correct_answer = chr(64 + int(correct_answer))
                else:
                    for option_index, option in enumerate(options):
                        if correct_answer == option:
                            correct_answer = chr(65 + option_index)
                            break
            raw_accepted = raw_question.get("accepted_answers") or raw_question.get(
                "acceptable_answers"
            )
            if isinstance(raw_accepted, str):
                accepted_answers = [raw_accepted]
            elif isinstance(raw_accepted, list):
                accepted_answers = [str(answer) for answer in raw_accepted if str(answer).strip()]
            else:
                accepted_answers = []
            questions.append(
                {
                    "question_type": question_type,
                    "question": question_text,
                    "options": options,
                    "correct_answer": correct_answer,
                    "accepted_answers": accepted_answers,
                    "explanation": str(
                        raw_question.get("explanation") or raw_question.get("analysis") or ""
                    ).strip(),
                    "grading_rubric": str(
                        raw_question.get("grading_rubric") or raw_question.get("rubric") or ""
                    ).strip(),
                }
            )
        title = payload.get("title") or payload.get("name") or "\u5b66\u4e60\u6d4b\u9a8c"
        normalized: dict[str, object] = {"title": title, "questions": questions}
        if include_passage:
            normalized["passage"] = str(payload.get("passage") or "").strip()
        return normalized

    @staticmethod
    def _source_labels(references: list[SearchResult]) -> list[str]:
        labels: list[str] = []
        for item in references:
            lesson_match = LESSON_PATTERN.search(item.text)
            lesson = (
                next((value for value in lesson_match.groups() if value), None)
                if lesson_match
                else None
            )
            tags = dict(item.tags)
            if lesson and not tags.get("lesson"):
                tags["lesson"] = f"\u7b2c {lesson} \u8bfe"
            label = format_source_label(item.source_name, item.location, tags)
            if label not in labels:
                labels.append(label)
        return labels

    @staticmethod
    def _format_quiz(
        *,
        title: str,
        questions: list[dict[str, object]],
        source_names: list[str],
        difficulty_label: str | None = None,
        quality_score: int | None = None,
    ) -> str:
        lines = [f"\u6d4b\u9a8c\uff1a{title}"]
        if difficulty_label:
            lines.append(f"\u96be\u5ea6\uff1a{difficulty_label}")
        if quality_score is not None:
            lines.append(
                f"\u9898\u76ee\u8d28\u68c0\uff1a\u901a\u8fc7\uff08"
                f"\u8d28\u91cf\u5206 {quality_score}/100\uff09"
            )
        if questions and questions[0].get("reading_passage"):
            lines.extend(
                [
                    "\n\u9605\u8bfb\u6750\u6599\uff1a",
                    str(questions[0].get("reading_passage")),
                    "\n\u8bf7\u6839\u636e\u9605\u8bfb\u6750\u6599\u4f5c\u7b54\uff1a",
                ]
            )
        for index, question in enumerate(questions, start=1):
            question_type = str(question.get("question_type", "choice"))
            type_label = {
                "choice": "\u9009\u62e9\u9898",
                "fill_blank": "\u586b\u7a7a\u9898",
                "translation": "\u7ffb\u8bd1\u9898",
                "sentence": "\u9020\u53e5\u9898",
            }.get(question_type, "\u7ec3\u4e60\u9898")
            lines.append(f"\n{index}. [{type_label}] {question['question']}")
            if question_type == "choice":
                for option_index, option in enumerate(question["options"]):
                    lines.append(
                        f"{chr(65 + option_index)}. {QuizService._clean_choice_option(str(option))}"
                    )
        lines.append(
            "\n\u63d0\u4ea4\u7b54\u6848\uff1a/answer 1:<\u9009\u9879>, 2:<\u4f60\u7684\u7b54\u6848>"
        )
        lines.append(
            "\u7cfb\u7edf\u4f1a\u5728\u4f60\u63d0\u4ea4\u540e\u518d\u5224\u9898\u3001"
            "\u516c\u5e03\u53c2\u8003\u7b54\u6848\u5e76\u8bb2\u89e3\u3002"
        )
        lines.append(
            "\u5e26\u6709\u7ffb\u8bd1\u6216\u9020\u53e5\u9898\u65f6\uff0c"
            "\u5efa\u8bae\u6bcf\u9898\u4e00\u884c\u63d0\u4ea4\u3002"
        )
        if source_names:
            lines.append(
                "\u53c2\u8003\u8d44\u6599\uff1a\n" + "\n".join(f"- {name}" for name in source_names)
            )
        return "\n".join(lines)

    @staticmethod
    def _clean_choice_option(option: str) -> str:
        return re.sub(r"^[A-Da-d]\s*[.:\uff1a\u3001)\uff09]\s*", "", option).strip()
