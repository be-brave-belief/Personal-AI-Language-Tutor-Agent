from __future__ import annotations

# ruff: noqa: E501  # Unicode escape literals are intentionally kept ASCII-safe on Windows.
import re
import uuid
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from tutor_agent.db import ConversationCoachSession, Database
from tutor_agent.repositories import ConversationCoachRepository, KnowledgeInsightRepository
from tutor_agent.services.ollama import OllamaClient, OllamaError

START_PREFIXES = (
    "\u5f00\u59cb\u65e5\u8bed\u4f1a\u8bdd",
    "\u5f00\u59cb\u4f1a\u8bdd",
    "\u65e5\u8bed\u4f1a\u8bdd",
    "\u65e5\u8bed\u5bf9\u8bdd",
    "/conversation start",
)
END_COMMANDS = ("\u7ed3\u675f\u65e5\u8bed\u4f1a\u8bdd", "\u7ed3\u675f\u4f1a\u8bdd", "/conversation end")
STATUS_COMMANDS = ("\u4f1a\u8bdd\u72b6\u6001", "/conversation status")
HISTORY_COMMANDS = ("\u4f1a\u8bdd\u8bb0\u5f55", "/conversations")
LEVEL_PATTERN = re.compile(r"\bN([1-5])\b", re.IGNORECASE)

SUMMARY_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "overall_feedback": {"type": "string"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "priority_corrections": {"type": "array", "items": {"type": "string"}},
        "new_vocabulary": {"type": "array", "items": {"type": "string"}},
        "next_recommendation": {"type": "string"},
        "weak_knowledge_tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "overall_feedback",
        "strengths",
        "priority_corrections",
        "new_vocabulary",
        "next_recommendation",
    ],
}


class ConversationSummary(BaseModel):
    overall_feedback: str = Field(min_length=1)
    strengths: list[str] = Field(default_factory=list, max_length=4)
    priority_corrections: list[str] = Field(default_factory=list, max_length=5)
    new_vocabulary: list[str] = Field(default_factory=list, max_length=6)
    next_recommendation: str = Field(min_length=1)
    weak_knowledge_tags: list[str] = Field(default_factory=list, max_length=5)


@dataclass(frozen=True)
class ConversationCoachReply:
    content: str


class ConversationCoachService:
    """A persistent, text-only Japanese role-play coach for Feishu private chat."""

    def __init__(
        self,
        *,
        database: Database,
        repository: ConversationCoachRepository,
        ollama: OllamaClient,
        insight_repository: KnowledgeInsightRepository | None = None,
    ) -> None:
        self.database = database
        self.repository = repository
        self.ollama = ollama
        self.insight_repository = insight_repository

    async def try_handle(
        self, *, user_id: int, conversation_id: int, text: str
    ) -> ConversationCoachReply | None:
        normalized = text.strip()
        lowered = normalized.lower()
        if lowered in {item.lower() for item in STATUS_COMMANDS}:
            return ConversationCoachReply(content=self._status(user_id=user_id))
        if lowered in {item.lower() for item in HISTORY_COMMANDS}:
            return ConversationCoachReply(content=self._history(user_id=user_id))
        if lowered in {item.lower() for item in END_COMMANDS}:
            return await self._end_session(user_id=user_id)
        if self._is_start_request(normalized):
            return self._start_session(
                user_id=user_id,
                conversation_id=conversation_id,
                request=normalized,
            )
        if normalized.startswith("/"):
            return None

        coach_session = self._get_active(user_id=user_id)
        if coach_session is None:
            return None
        return await self._continue_session(coach_session=coach_session)

    def _start_session(
        self, *, user_id: int, conversation_id: int, request: str
    ) -> ConversationCoachReply:
        level, scenario, correction_style = self._parse_start_request(request)
        with self.database.session() as session:
            self.repository.start_session(
                session,
                session_id=str(uuid.uuid4()),
                user_id=user_id,
                conversation_id=conversation_id,
                level=level,
                scenario=scenario,
                correction_style=correction_style,
            )
        correction_label = {
            "strict": "\u6bcf\u8f6e\u7ea0\u9519",
            "gentle": "\u5c11\u91cf\u7ea0\u9519",
            "balanced": "\u5173\u952e\u7ea0\u9519",
        }[correction_style]
        return ConversationCoachReply(
            content=(
                "\u65e5\u8bed\u6587\u5b57\u4f1a\u8bdd\u7ec3\u4e60\u5df2\u5f00\u59cb\u3002\n"
                f"\u573a\u666f\uff1a{scenario}\n"
                f"\u96be\u5ea6\uff1a{level}\n"
                f"\u7ea0\u9519\u65b9\u5f0f\uff1a{correction_label}\n\n"
                f"{self._opening_line(scenario)}\n"
                "\u8bf7\u7528\u65e5\u8bed\u7ee7\u7eed\u4f1a\u8bdd\u3002\u60f3\u7ed3\u675f\u65f6\u53d1\u9001\uff1a\u7ed3\u675f\u65e5\u8bed\u4f1a\u8bdd"
            )
        )

    async def _continue_session(
        self, *, coach_session: ConversationCoachSession
    ) -> ConversationCoachReply:
        history = self._session_history(coach_session, limit=16)
        prompt = [
            {
                "role": "system",
                "content": self._coach_prompt(coach_session),
            },
            *[{"role": role, "content": content} for role, content in history],
        ]
        try:
            answer = await self.ollama.chat(prompt)
        except OllamaError:
            return ConversationCoachReply(
                content="\u6682\u65f6\u65e0\u6cd5\u7ee7\u7eed\u4f1a\u8bdd\uff0c\u8bf7\u786e\u8ba4 Ollama \u6b63\u5728\u8fd0\u884c\u540e\u91cd\u8bd5\u3002"
            )
        with self.database.session() as session:
            self.repository.increment_turn(session, session_id=coach_session.id)
        return ConversationCoachReply(content=answer)

    async def _end_session(self, *, user_id: int) -> ConversationCoachReply:
        coach_session = self._get_active(user_id=user_id)
        if coach_session is None:
            return ConversationCoachReply(content="\u5f53\u524d\u6ca1\u6709\u8fdb\u884c\u4e2d\u7684\u65e5\u8bed\u4f1a\u8bdd\u7ec3\u4e60\u3002")
        history = self._session_history(coach_session, limit=80)
        transcript = "\n".join(f"{role}: {content}" for role, content in history)
        summary = await self._create_summary(coach_session, transcript)
        with self.database.session() as session:
            self.repository.end_session(
                session,
                session_id=coach_session.id,
                summary=summary.model_dump(),
            )
            if self.insight_repository is not None:
                for tag in summary.weak_knowledge_tags:
                    self.insight_repository.record_observation(
                        session,
                        user_id=user_id,
                        knowledge_tag=tag,
                        source_type="conversation",
                        error_category="conversation_feedback",
                        detail=summary.overall_feedback,
                    )
        return ConversationCoachReply(content=self._format_summary(coach_session, summary))

    async def _create_summary(
        self, coach_session: ConversationCoachSession, transcript: str
    ) -> ConversationSummary:
        fallback = self._fallback_summary(coach_session)
        if not transcript.strip():
            return fallback
        prompt = [
            {
                "role": "system",
                "content": (
                    "Return JSON only. You are a Japanese conversation teacher. "
                    "Summarize the learner's completed text conversation in concise Chinese. "
                    "Do not invent mistakes, vocabulary, scores, or facts not supported by the transcript. "
                    "Focus on useful corrections and the next practice step. Return up to five "
                    "weak_knowledge_tags only when the transcript provides clear evidence."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Level: {coach_session.level}\nScenario: {coach_session.scenario}\n"
                    f"Transcript:\n{transcript[-12_000:]}"
                ),
            },
        ]
        try:
            payload = await self.ollama.chat_json(prompt, SUMMARY_SCHEMA)
            return ConversationSummary.model_validate(self._normalize_summary(payload, fallback))
        except (OllamaError, ValidationError):
            return fallback

    def _status(self, *, user_id: int) -> str:
        coach_session = self._get_active(user_id=user_id)
        if coach_session is None:
            return (
                "\u5f53\u524d\u6ca1\u6709\u8fdb\u884c\u4e2d\u7684\u65e5\u8bed\u4f1a\u8bdd\u7ec3\u4e60\u3002"
                "\u53d1\u9001\uff1a\u5f00\u59cb\u65e5\u8bed\u4f1a\u8bdd N4 \u4fbf\u5229\u5e97\u8d2d\u7269"
            )
        correction_label = {
            "strict": "\u6bcf\u8f6e\u7ea0\u9519",
            "gentle": "\u5c11\u91cf\u7ea0\u9519",
            "balanced": "\u5173\u952e\u7ea0\u9519",
        }[coach_session.correction_style]
        return (
            "\u5f53\u524d\u65e5\u8bed\u4f1a\u8bdd\u7ec3\u4e60\uff1a\n"
            f"\u573a\u666f\uff1a{coach_session.scenario}\n"
            f"\u96be\u5ea6\uff1a{coach_session.level}\n"
            f"\u7ea0\u9519\u65b9\u5f0f\uff1a{correction_label}\n"
            f"\u5df2\u5b8c\u6210\u4f1a\u8bdd\u8f6e\u6b21\uff1a{coach_session.turn_count}"
        )

    def _history(self, *, user_id: int) -> str:
        with self.database.session() as session:
            sessions = self.repository.recent_sessions(session, user_id=user_id)
        if not sessions:
            return "\u8fd8\u6ca1\u6709\u65e5\u8bed\u4f1a\u8bdd\u7ec3\u4e60\u8bb0\u5f55\u3002"
        lines = ["\u6700\u8fd1\u65e5\u8bed\u4f1a\u8bdd\u7ec3\u4e60\u8bb0\u5f55\uff1a"]
        for item in sessions:
            status = "\u8fdb\u884c\u4e2d" if item.status == "active" else "\u5df2\u7ed3\u675f"
            lines.append(
                f"\u2022 {item.started_at.date()}\uff1a{item.level} | {item.scenario} | "
                f"{item.turn_count} \u8f6e | {status}"
            )
        return "\n".join(lines)

    def _get_active(self, *, user_id: int) -> ConversationCoachSession | None:
        with self.database.session() as session:
            return self.repository.get_active(session, user_id=user_id)

    def _session_history(
        self, coach_session: ConversationCoachSession, *, limit: int
    ) -> list[tuple[str, str]]:
        with self.database.session() as session:
            messages = self.repository.recent_messages(
                session,
                conversation_id=coach_session.conversation_id,
                started_at=coach_session.started_at,
                limit=limit,
            )
        excluded = {item.lower() for item in END_COMMANDS}
        return [
            (item.role, item.content)
            for item in messages
            if item.content.strip().lower() not in excluded
        ]

    @staticmethod
    def _is_start_request(text: str) -> bool:
        lowered = text.lower().strip()
        return any(lowered.startswith(prefix.lower()) for prefix in START_PREFIXES)

    @staticmethod
    def _parse_start_request(request: str) -> tuple[str, str, str]:
        remainder = request.strip()
        for prefix in START_PREFIXES:
            if remainder.lower().startswith(prefix.lower()):
                remainder = remainder[len(prefix) :].strip(" \u3000:-\uff1a")
                break
        match = LEVEL_PATTERN.search(remainder)
        level = f"N{match.group(1)}" if match else "N5"
        if match:
            remainder = (remainder[: match.start()] + remainder[match.end() :]).strip(" \u3000:-\uff1a")
        if "\u4e25\u683c\u7ea0\u9519" in remainder:
            correction_style = "strict"
            remainder = remainder.replace("\u4e25\u683c\u7ea0\u9519", "")
        elif "\u5c11\u7ea0\u9519" in remainder or "\u8f7b\u5ea6\u7ea0\u9519" in remainder:
            correction_style = "gentle"
            remainder = remainder.replace("\u5c11\u7ea0\u9519", "").replace("\u8f7b\u5ea6\u7ea0\u9519", "")
        else:
            correction_style = "balanced"
        scenario = remainder.strip(" \u3000:-\uff1a") or "\u65e5\u5e38\u4ea4\u6d41"
        return level, scenario[:120], correction_style

    @staticmethod
    def _opening_line(scenario: str) -> str:
        if "\u4fbf\u5229\u5e97" in scenario or "\u8d2d\u7269" in scenario:
            return "\u5e97\u5458\uff1a\u3044\u3089\u3063\u3057\u3083\u3044\u307e\u305b\u3002\u4f55\u3092\u304a\u63a2\u3057\u3067\u3059\u304b\u3002"
        if "\u9762\u8bd5" in scenario:
            return "\u9762\u63a5\u5b98\uff1a\u3053\u3093\u306b\u3061\u306f\u3002\u7c21\u5358\u306b\u81ea\u5df1\u7d39\u4ecb\u3092\u3057\u3066\u304f\u3060\u3055\u3044\u3002"
        if "\u65c5\u884c" in scenario:
            return "\u73fe\u5730\u306e\u4eba\uff1a\u3053\u3093\u306b\u3061\u306f\u3002\u4f55\u304b\u304a\u624b\u4f1d\u3044\u3057\u307e\u3057\u3087\u3046\u304b\u3002"
        if "\u5b66\u6821" in scenario:
            return "\u5148\u751f\uff1a\u3053\u3093\u306b\u3061\u306f\u3002\u4eca\u65e5\u306f\u3069\u3046\u3057\u307e\u3057\u305f\u304b\u3002"
        return "\u3053\u3093\u306b\u3061\u306f\u3002\u4eca\u65e5\u306f\u3069\u3093\u306a\u4e00\u65e5\u3067\u3057\u305f\u304b\u3002"

    @staticmethod
    def _coach_prompt(coach_session: ConversationCoachSession) -> str:
        correction_instruction = {
            "strict": "After every learner turn, correct all clear errors concisely.",
            "gentle": "Prioritize smooth conversation; correct only errors that block understanding.",
            "balanced": "Correct one or two important errors after each learner turn when useful.",
        }[coach_session.correction_style]
        return "\n".join(
            [
                "You are a patient Japanese text conversation coach.",
                f"Scenario: {coach_session.scenario}.",
                f"Learner level: {coach_session.level}.",
                "Stay in the assigned role and reply primarily in natural Japanese.",
                correction_instruction,
                "When correcting, use the plain-text heading \u5c0f\u63d0\u793a\uff1a and explain briefly in Chinese.",
                "Keep each response short enough for a chat conversation.",
                "Do not use Markdown, tables, source sections, fake scores, or invented learner history.",
            ]
        )

    @staticmethod
    def _normalize_summary(
        payload: dict[str, object], fallback: ConversationSummary
    ) -> dict[str, object]:
        normalized = dict(payload)
        normalized["overall_feedback"] = str(
            normalized.get("overall_feedback") or fallback.overall_feedback
        ).strip()
        normalized["next_recommendation"] = str(
            normalized.get("next_recommendation") or fallback.next_recommendation
        ).strip()
        for field in (
            "strengths",
            "priority_corrections",
            "new_vocabulary",
            "weak_knowledge_tags",
        ):
            value = normalized.get(field)
            normalized[field] = [str(item).strip() for item in value if str(item).strip()] if isinstance(value, list) else []
        return normalized

    @staticmethod
    def _fallback_summary(coach_session: ConversationCoachSession) -> ConversationSummary:
        return ConversationSummary(
            overall_feedback="\u5df2\u5b8c\u6210\u672c\u6b21\u65e5\u8bed\u4f1a\u8bdd\u7ec3\u4e60\u3002\u53ef\u7ed3\u5408\u4e0a\u65b9\u5bf9\u8bdd\u7ee7\u7eed\u590d\u4e60\u3002",
            strengths=[],
            priority_corrections=[],
            new_vocabulary=[],
            weak_knowledge_tags=[],
            next_recommendation=(
                f"\u4e0b\u6b21\u7ee7\u7eed\u4ee5\u201c{coach_session.scenario}\u201d\u4e3a\u573a\u666f\u8fdb\u884c "
                f"{coach_session.level} \u7ea7\u522b\u5bf9\u8bdd\u7ec3\u4e60\u3002"
            ),
        )

    @staticmethod
    def _format_summary(
        coach_session: ConversationCoachSession, summary: ConversationSummary
    ) -> str:
        lines = [
            "\u65e5\u8bed\u4f1a\u8bdd\u7ec3\u4e60\u603b\u7ed3\uff1a",
            f"\u573a\u666f\uff1a{coach_session.scenario}",
            f"\u96be\u5ea6\uff1a{coach_session.level}",
            f"\u5b8c\u6210\u4f1a\u8bdd\u8f6e\u6b21\uff1a{coach_session.turn_count}",
            f"\u603b\u4f53\u53cd\u9988\uff1a{summary.overall_feedback}",
        ]
        if summary.strengths:
            lines.append("\n\u4f60\u7528\u5f97\u597d\u7684\u5730\u65b9\uff1a")
            lines.extend(f"\u2022 {item}" for item in summary.strengths)
        if summary.priority_corrections:
            lines.append("\n\u5efa\u8bae\u6539\u8fdb\uff1a")
            lines.extend(f"\u2022 {item}" for item in summary.priority_corrections)
        if summary.new_vocabulary:
            lines.append("\n\u53ef\u590d\u4e60\u7684\u8bcd\u6c47\uff1a")
            lines.extend(f"\u2022 {item}" for item in summary.new_vocabulary)
        lines.extend(["", f"\u4e0b\u6b21\u5efa\u8bae\uff1a{summary.next_recommendation}"])
        return "\n".join(lines)
