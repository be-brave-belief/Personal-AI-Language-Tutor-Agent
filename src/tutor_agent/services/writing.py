from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from tutor_agent.db import Database
from tutor_agent.rag.tags import format_source_label
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import KnowledgeInsightRepository, WritingRepository
from tutor_agent.services.ollama import OllamaClient, OllamaError

WRITING_PREFIXES = ("/write", "/essay", "批改作文", "作文批改", "批改日语")
WRITING_HISTORY_COMMANDS = ("/writings", "作文记录")


class Searcher(Protocol):
    async def retrieve(self, query: str) -> list[SearchResult]: ...


class WritingIssue(BaseModel):
    original: str = Field(min_length=1)
    correction: str = Field(min_length=1)
    explanation: str = Field(min_length=1)


class WritingFeedback(BaseModel):
    overall_score: int = Field(ge=0, le=100)
    grammar_score: int = Field(ge=0, le=100)
    vocabulary_score: int = Field(ge=0, le=100)
    naturalness_score: int = Field(ge=0, le=100)
    summary: str = Field(min_length=1)
    corrected_text: str = Field(min_length=1)
    natural_version: str = Field(min_length=1)
    issues: list[WritingIssue] = Field(default_factory=list, max_length=8)
    knowledge_tags: list[str] = Field(default_factory=list, max_length=5)


WRITING_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "overall_score": {"type": "integer"},
        "grammar_score": {"type": "integer"},
        "vocabulary_score": {"type": "integer"},
        "naturalness_score": {"type": "integer"},
        "summary": {"type": "string"},
        "corrected_text": {"type": "string"},
        "natural_version": {"type": "string"},
        "knowledge_tags": {"type": "array", "items": {"type": "string"}},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "original": {"type": "string"},
                    "correction": {"type": "string"},
                    "explanation": {"type": "string"},
                },
                "required": ["original", "correction", "explanation"],
            },
        },
    },
    "required": [
        "overall_score",
        "grammar_score",
        "vocabulary_score",
        "naturalness_score",
        "summary",
        "corrected_text",
        "natural_version",
        "issues",
    ],
}


@dataclass(frozen=True)
class WritingReply:
    content: str


class WritingService:
    def __init__(
        self,
        *,
        database: Database,
        repository: WritingRepository,
        ollama: OllamaClient,
        retriever: Searcher | None,
        insight_repository: KnowledgeInsightRepository | None = None,
    ) -> None:
        self.database = database
        self.repository = repository
        self.ollama = ollama
        self.retriever = retriever
        self.insight_repository = insight_repository

    async def try_handle(self, *, user_id: int, text: str) -> WritingReply | None:
        normalized = text.strip()
        if normalized.lower() in {command.lower() for command in WRITING_HISTORY_COMMANDS}:
            return self._show_history(user_id=user_id)
        if not self._starts_with(normalized, WRITING_PREFIXES):
            return None
        return await self._review_writing(user_id=user_id, text=normalized)

    @staticmethod
    def _starts_with(text: str, prefixes: tuple[str, ...]) -> bool:
        lowered = text.lower()
        return any(lowered.startswith(prefix.lower()) for prefix in prefixes)

    async def _review_writing(self, *, user_id: int, text: str) -> WritingReply:
        original = self._value_after_prefix(text)
        if len(original) < 2:
            return WritingReply(
                content="请在命令后附上需要批改的日语作文，例如：批改作文 私は昨日..."
            )
        references = await self.retriever.retrieve(original) if self.retriever is not None else []
        excerpts = "\n\n".join(
            f"Source: {item.source_name} ({item.location})\nExcerpt: {item.text}"
            for item in references
        )
        prompt = [
            {
                "role": "system",
                "content": (
                    "Return JSON only. You are a precise Japanese writing teacher. "
                    "Use Chinese for all feedback. Preserve the learner's intended meaning. "
                    "Score grammar, vocabulary, and naturalness from 0 to 100. "
                    "corrected_text should be a minimal correction; natural_version should be a "
                    "more natural Japanese rewrite. You must fill every field with non-empty, "
                    "meaningful text. For a correct sentence, corrected_text may repeat "
                    "the original "
                    "and natural_version may be a slightly expanded natural sentence. List only "
                    "important issues. Also return up to five concise knowledge_tags for actual "
                    "grammar or vocabulary weaknesses found in the writing. Do not invent sources."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Learner's Japanese writing:\n{original}\n\n"
                    "Optional local study excerpts:\n"
                    f"{excerpts or 'No matching local excerpts found.'}"
                ),
            },
        ]
        try:
            payload = await self.ollama.chat_json(prompt, WRITING_SCHEMA)
            feedback = WritingFeedback.model_validate(
                self._normalize_feedback_payload(payload, original)
            )
        except (OllamaError, ValidationError):
            return WritingReply(content="暂时无法完成作文批改，请确认 Ollama 正在运行后重试。")

        source_names = self._source_labels(references)
        with self.database.session() as session:
            submission_id = str(uuid.uuid4())
            self.repository.create_submission(
                session,
                submission_id=submission_id,
                user_id=user_id,
                original_text=original,
                overall_score=feedback.overall_score,
                grammar_score=feedback.grammar_score,
                vocabulary_score=feedback.vocabulary_score,
                naturalness_score=feedback.naturalness_score,
                corrected_text=feedback.corrected_text,
                natural_version=feedback.natural_version,
                feedback=feedback.model_dump(),
                source_names=source_names,
            )
            if self.insight_repository is not None:
                for index, tag in enumerate(feedback.knowledge_tags[:5]):
                    issue = feedback.issues[index] if index < len(feedback.issues) else None
                    original_text = issue.original if issue is not None else original
                    corrected_text = (
                        issue.correction if issue is not None else feedback.corrected_text
                    )
                    explanation = issue.explanation if issue is not None else feedback.summary
                    self.insight_repository.record_observation(
                        session,
                        user_id=user_id,
                        knowledge_tag=tag,
                        source_type="writing",
                        error_category="writing_feedback",
                        detail=explanation,
                    )
                    self.insight_repository.record_error_event(
                        session,
                        user_id=user_id,
                        knowledge_tag=tag,
                        source_type="writing",
                        source_id=f"{submission_id}:issue:{index + 1}",
                        error_category="writing_feedback",
                        original_text=original_text,
                        corrected_text=corrected_text,
                        explanation=explanation,
                    )
        return WritingReply(content=self._format_feedback(original, feedback, source_names))

    def _show_history(self, *, user_id: int) -> WritingReply:
        with self.database.session() as session:
            items = self.repository.recent_submissions(session, user_id=user_id)
        if not items:
            return WritingReply(content="还没有保存的作文批改记录。")
        lines = ["最近作文批改记录："]
        for item in items:
            preview = re.sub(r"\s+", " ", item.original_text).strip()[:48]
            lines.append(
                f"- {item.created_at.date()}：总分 {item.overall_score} 分｜{preview}"
            )
        return WritingReply(content="\n".join(lines))

    @staticmethod
    def _value_after_prefix(text: str) -> str:
        lowered = text.lower()
        for prefix in WRITING_PREFIXES:
            if lowered.startswith(prefix.lower()):
                return text[len(prefix) :].strip(" ：:")
        return ""

    @staticmethod
    def _source_labels(references: list[SearchResult]) -> list[str]:
        labels: list[str] = []
        for item in references:
            label = format_source_label(item.source_name, item.location, item.tags)
            if label not in labels:
                labels.append(label)
        return labels

    @staticmethod
    def _normalize_feedback_payload(
        payload: dict[str, object], original: str
    ) -> dict[str, object]:
        normalized = dict(payload)
        normalized["summary"] = str(
            normalized.get("summary") or "已完成作文批改，请查看下方修改建议。"
        ).strip()
        normalized["corrected_text"] = str(
            normalized.get("corrected_text") or original
        ).strip()
        normalized["natural_version"] = str(
            normalized.get("natural_version") or normalized["corrected_text"]
        ).strip()
        if not isinstance(normalized.get("issues"), list):
            normalized["issues"] = []
        if not isinstance(normalized.get("knowledge_tags"), list):
            normalized["knowledge_tags"] = []
        return normalized

    @staticmethod
    def _format_feedback(
        original: str, feedback: WritingFeedback, source_names: list[str]
    ) -> str:
        lines = [
            "日语作文批改：",
            f"综合评分：{feedback.overall_score} 分",
            (
                f"语法：{feedback.grammar_score} 分｜词汇：{feedback.vocabulary_score} 分｜"
                f"自然度：{feedback.naturalness_score} 分"
            ),
            f"总体评价：{feedback.summary}",
            "\n原文：",
            original,
            "\n修改版：",
            feedback.corrected_text,
            "\n更自然的表达：",
            feedback.natural_version,
        ]
        if feedback.issues:
            lines.append("\n重点修改：")
            for index, issue in enumerate(feedback.issues, start=1):
                lines.extend(
                    [
                        f"{index}. 原句：{issue.original}",
                        f"   建议：{issue.correction}",
                        f"   说明：{issue.explanation}",
                    ]
                )
        if source_names:
            lines.append("\n参考资料：\n" + "\n".join(f"- {name}" for name in source_names))
        return "\n".join(lines)
