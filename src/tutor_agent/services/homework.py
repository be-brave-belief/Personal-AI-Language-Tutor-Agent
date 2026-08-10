from __future__ import annotations

# ruff: noqa: E501  # Unicode escape literals preserve UTF-8 output through Windows shells.
import re
import uuid
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError, field_validator

from tutor_agent.db import Database
from tutor_agent.rag.tags import format_source_label
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import HomeworkRepository, KnowledgeInsightRepository
from tutor_agent.services.ollama import OllamaClient, OllamaError

HOMEWORK_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "detected_language": {"type": "string"},
        "homework_type": {"type": "string"},
        "ocr_text": {"type": "string"},
        "overall_feedback": {"type": "string"},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_number": {"type": "string"},
                    "prompt": {"type": "string"},
                    "learner_answer": {"type": "string"},
                    "reference_answer": {"type": "string"},
                    "verdict": {"type": "string"},
                    "feedback": {"type": "string"},
                    "corrected_answer": {"type": "string"},
                    "knowledge_tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["prompt", "verdict", "feedback"],
            },
        },
    },
    "required": ["detected_language", "homework_type", "ocr_text", "overall_feedback", "items"],
}


class Retriever(Protocol):
    async def retrieve(self, query: str) -> list[SearchResult]: ...


class HomeworkItem(BaseModel):
    item_number: str | None = None
    prompt: str = ""
    learner_answer: str | None = None
    reference_answer: str | None = None
    verdict: str = "uncertain"
    feedback: str = ""
    corrected_answer: str | None = None
    knowledge_tags: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("verdict", mode="before")
    @classmethod
    def normalize_verdict(cls, value: object) -> str:
        normalized = str(value or "uncertain").strip().lower()
        aliases = {
            "\u6b63\u786e": "correct",
            "\u5bf9": "correct",
            "correct": "correct",
            "incorrect": "incorrect",
            "\u9519\u8bef": "incorrect",
            "\u9519": "incorrect",
            "\u4e0d\u6b63\u786e": "incorrect",
            "uncertain": "uncertain",
            "\u65e0\u6cd5\u786e\u8ba4": "uncertain",
            "\u4e0d\u786e\u5b9a": "uncertain",
            "not_answered": "not_answered",
            "\u672a\u4f5c\u7b54": "not_answered",
            "\u6ca1\u6709\u7b54\u6848": "not_answered",
        }
        return aliases.get(normalized, "uncertain")


class HomeworkAnalysis(BaseModel):
    detected_language: str = "unknown"
    homework_type: str = "\u56fe\u7247\u4f5c\u4e1a"
    ocr_text: str = ""
    overall_feedback: str = "\u5df2\u5b8c\u6210\u56fe\u7247\u8bc6\u522b\u3002"
    items: list[HomeworkItem] = Field(default_factory=list)


@dataclass(frozen=True)
class HomeworkReply:
    content: str


class HomeworkService:
    """Use a local Ollama vision model for OCR and carefully-scoped homework feedback."""

    def __init__(
        self,
        *,
        database: Database,
        repository: HomeworkRepository,
        ollama: OllamaClient,
        vision_model: str,
        retriever: Retriever | None = None,
        insight_repository: KnowledgeInsightRepository | None = None,
    ) -> None:
        self.database = database
        self.repository = repository
        self.ollama = ollama
        self.vision_model = vision_model
        self.retriever = retriever
        self.insight_repository = insight_repository

    async def analyze(
        self, *, user_id: int, message_id: str, image_bytes: bytes
    ) -> HomeworkReply:
        prompt: list[dict[str, object]] = [
            {
                "role": "system",
                "content": (
                    "\u4f60\u662f\u4e25\u8c28\u7684\u4e2d\u65e5\u82f1\u8bed\u8a00\u4f5c\u4e1a OCR \u4e0e\u6279\u6539\u52a9\u624b\u3002"
                    "\u5148\u51c6\u786e\u8f6c\u5f55\u56fe\u7247\u4e2d\u53ef\u8fa8\u8bc6\u7684\u9898\u5e72\u3001\u9009\u9879\u548c\u5b66\u4e60\u8005\u4f5c\u7b54\uff0c\u518d\u8fdb\u884c\u6279\u6539\u3002"
                    "\u53ea\u8bc4\u4ef7\u770b\u5f97\u6e05\u7684\u5185\u5bb9\uff1b\u624b\u5199\u6587\u5b57\u6216\u7b54\u6848\u4e0d\u6e05\u6670\u65f6\u4f7f\u7528 verdict=uncertain\uff0c"
                    "\u5e76\u5728\u53cd\u9988\u4e2d\u660e\u786e\u8bf4\u660e\u201c\u65e0\u6cd5\u786e\u8ba4\u201d\uff0c\u7edd\u4e0d\u731c\u6d4b\u3002"
                    "\u56fe\u4e2d\u6ca1\u6709\u5b66\u751f\u7b54\u6848\u65f6\u4f7f\u7528 verdict=not_answered\uff0c"
                    "\u6309\u9898\u76ee\u8bb2\u89e3\u800c\u4e0d\u662f\u5047\u88c5\u5df2\u6279\u6539\u3002"
                    "\u4e0d\u8981\u634f\u9020\u6559\u6750\u3001\u6765\u6e90\u3001\u5f97\u5206\u6216\u53c2\u8003\u7b54\u6848\u3002\u53cd\u9988\u4f7f\u7528\u7b80\u6d01\u4e2d\u6587\u3002"
                ),
            },
            {
                "role": "user",
                "content": (
                    "\u8bf7\u8bc6\u522b\u8fd9\u5f20\u8bed\u8a00\u5b66\u4e60\u4f5c\u4e1a\u56fe\u7247\u5e76\u4e25\u683c\u6309 JSON schema \u8fd4\u56de\u3002"
                    "\u6bcf\u9053\u53ef\u8bc6\u522b\u9898\u76ee\u4e00\u4e2a items \u6761\u76ee\uff1b\u6700\u591a 12 \u9898\u3002"
                    "learner_answer / reference_answer / corrected_answer \u65e0\u6cd5\u786e\u5b9a\u65f6\u7559\u7a7a\u5b57\u7b26\u4e32\u3002"
                    "verdict \u53ea\u80fd\u4e3a correct\u3001incorrect\u3001uncertain\u3001not_answered\u3002"
                ),
            },
        ]
        try:
            payload = await self.ollama.chat_json_with_image(
                prompt,
                image_bytes,
                HOMEWORK_SCHEMA,
                model=self.vision_model,
            )
            analysis = HomeworkAnalysis.model_validate(self._normalize_payload(payload))
        except (OllamaError, ValidationError):
            return HomeworkReply(
                content=(
                    "\u6682\u65f6\u65e0\u6cd5\u8bc6\u522b\u56fe\u7247\u4f5c\u4e1a\u3002"
                    "\u8bf7\u786e\u8ba4 Ollama \u6b63\u5728\u8fd0\u884c\uff0c\u4e14\u5df2\u5b89\u88c5\u89c6\u89c9\u6a21\u578b "
                    f"\u201c{self.vision_model}\u201d\u3002"
                )
            )

        references = await self._retrieve(analysis.ocr_text)
        source_names = self._source_labels(references)
        with self.database.session() as session:
            submission_id = str(uuid.uuid4())
            self.repository.create_submission(
                session,
                submission_id=submission_id,
                user_id=user_id,
                message_id=message_id,
                detected_language=analysis.detected_language[:16] or "unknown",
                homework_type=analysis.homework_type[:128] or "\u56fe\u7247\u4f5c\u4e1a",
                ocr_text=analysis.ocr_text,
                analysis=analysis.model_dump(),
                source_names=source_names,
            )
            if self.insight_repository is not None:
                for index, item in enumerate(analysis.items, start=1):
                    # Only a confirmed incorrect answer is evidence of an error.
                    # uncertain/not_answered must never lower mastery or pollute the trail.
                    if item.verdict != "incorrect":
                        continue
                    for tag in item.knowledge_tags[:5]:
                        self.insight_repository.record_observation(
                            session,
                            user_id=user_id,
                            knowledge_tag=tag,
                            source_type="homework",
                            error_category="incorrect_homework",
                            detail=item.feedback[:1000],
                        )
                        self.insight_repository.record_error_event(
                            session,
                            user_id=user_id,
                            knowledge_tag=tag,
                            source_type="homework",
                            source_id=f"{submission_id}:item:{item.item_number or index}",
                            error_category="incorrect_homework",
                            original_text=item.learner_answer,
                            corrected_text=item.corrected_answer or item.reference_answer,
                            explanation=item.feedback,
                        )
        return HomeworkReply(content=self._format_analysis(analysis, source_names))

    async def _retrieve(self, ocr_text: str) -> list[SearchResult]:
        query = re.sub(r"\s+", " ", ocr_text).strip()
        if self.retriever is None or len(query) < 4:
            return []
        try:
            return await self.retriever.retrieve(query[:1_200])
        except Exception:
            return []

    @staticmethod
    def _normalize_payload(payload: dict[str, object]) -> dict[str, object]:
        normalized = dict(payload)
        detected_language = normalized.get("detected_language") or "unknown"
        homework_type = normalized.get("homework_type") or "\u56fe\u7247\u4f5c\u4e1a"
        normalized["detected_language"] = str(detected_language).strip()
        normalized["homework_type"] = str(homework_type).strip()
        normalized["ocr_text"] = str(normalized.get("ocr_text") or "").strip()[:8_000]
        normalized["overall_feedback"] = str(
            normalized.get("overall_feedback") or "\u5df2\u5b8c\u6210\u56fe\u7247\u8bc6\u522b\u4e0e\u4f5c\u4e1a\u5206\u6790\u3002"
        ).strip()
        raw_items = normalized.get("items")
        normalized["items"] = raw_items[:12] if isinstance(raw_items, list) else []
        return normalized

    @staticmethod
    def _source_labels(references: list[SearchResult]) -> list[str]:
        labels: list[str] = []
        for item in references:
            label = format_source_label(item.source_name, item.location, item.tags)
            if label not in labels:
                labels.append(label)
        return labels

    @staticmethod
    def _format_analysis(analysis: HomeworkAnalysis, source_names: list[str]) -> str:
        lines = [
            "\u56fe\u7247\u4f5c\u4e1a\u8bc6\u522b\u4e0e\u6279\u6539\uff1a",
            f"\u4f5c\u4e1a\u7c7b\u578b\uff1a{analysis.homework_type}",
            f"\u603b\u4f53\u53cd\u9988\uff1a{analysis.overall_feedback}",
        ]
        if analysis.ocr_text:
            lines.extend(["", "\u8bc6\u522b\u6587\u5b57\uff1a", analysis.ocr_text])
        else:
            lines.extend([
                "",
                "\u8bc6\u522b\u6587\u5b57\uff1a",
                "\u672a\u80fd\u53ef\u9760\u8bc6\u522b\u51fa\u6587\u5b57\uff0c"
                "\u8bf7\u62cd\u6444\u5f97\u66f4\u6e05\u6670\u3001\u5b8c\u6574\u540e\u91cd\u65b0\u53d1\u9001\u3002",
            ])

        if analysis.items:
            lines.extend(["", "\u9010\u9898\u53cd\u9988\uff1a"])
            verdict_labels = {
                "correct": "\u6b63\u786e",
                "incorrect": "\u9700\u8981\u4fee\u6539",
                "uncertain": "\u65e0\u6cd5\u786e\u8ba4",
                "not_answered": "\u672a\u8bc6\u522b\u5230\u4f5c\u7b54",
            }
            for index, item in enumerate(analysis.items, start=1):
                number = item.item_number or str(index)
                lines.append(f"{number}. {verdict_labels[item.verdict]}")
                if item.prompt:
                    lines.append(f"   \u9898\u76ee\uff1a{item.prompt}")
                if item.learner_answer:
                    lines.append(f"   \u4f60\u7684\u7b54\u6848\uff1a{item.learner_answer}")
                if item.reference_answer:
                    lines.append(f"   \u53c2\u8003\u7b54\u6848\uff1a{item.reference_answer}")
                if item.corrected_answer and item.corrected_answer != item.reference_answer:
                    lines.append(f"   \u5efa\u8bae\u7b54\u6848\uff1a{item.corrected_answer}")
                if item.feedback:
                    lines.append(f"   \u8bb2\u89e3\uff1a{item.feedback}")
        else:
            lines.extend([
                "",
                "\u672a\u8bc6\u522b\u5230\u53ef\u9010\u9898\u6279\u6539\u7684\u5185\u5bb9\u3002"
                "\u53ef\u53d1\u9001\u66f4\u6e05\u6670\u7684\u6574\u9875\u4f5c\u4e1a\u56fe\u7247\uff0c"
                "\u6216\u5728\u56fe\u7247\u540e\u8865\u5145\u4f60\u7684\u7b54\u6848\u3002",
            ])

        if source_names:
            lines.append(
                "\n\u76f8\u5173\u5b66\u4e60\u8d44\u6599\uff08\u4f9b\u590d\u4e60\uff09\uff1a\n"
                + "\n".join(f"- {name}" for name in source_names)
            )
        return "\n".join(lines)
