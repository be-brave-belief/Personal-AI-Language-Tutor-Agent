from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from tutor_agent.config import Settings
from tutor_agent.db import Database
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import KnowledgeInsightRepository, LearningRepository
from tutor_agent.services.ollama import OllamaClient, OllamaError

PROFILE_SHOW = ("/profile", "\u5b66\u4e60\u6863\u6848")
GOAL_PREFIXES = ("/goal", "\u8bbe\u7f6e\u76ee\u6807")
LEVEL_PREFIXES = ("/level", "\u8bbe\u7f6e\u6c34\u5e73")
LANGUAGE_PREFIXES = ("/languages", "\u8bbe\u7f6e\u5b66\u4e60\u8bed\u8a00")
DAILY_PREFIXES = ("/daily", "\u8bbe\u7f6e\u6bcf\u65e5\u65f6\u957f")
PREFERENCE_PREFIXES = ("/preference", "\u8bbe\u7f6e\u504f\u597d")
WORD_ADD_PREFIXES = ("/word add", "\u52a0\u5165\u5355\u8bcd\u672c")
WORD_LIST = ("/words", "\u5355\u8bcd\u672c")
REVIEW_START = ("/review", "\u590d\u4e60\u5355\u8bcd")
REVIEW_SUBMIT = ("/review-answer", "\u63d0\u4ea4\u590d\u4e60")
SUMMARY = ("/summary", "\u4eca\u65e5\u5b66\u4e60\u603b\u7ed3")
INSIGHT_HISTORY = (
    "/insights",
    "\u9519\u8bef\u77e5\u8bc6\u70b9",
    "\u6211\u7684\u9519\u8bef\u77e5\u8bc6\u70b9",
)
ERROR_TRACKING = (
    "/learning-errors",
    "/errors",
    "\u9519\u8bef\u8ffd\u8e2a",
    "\u957f\u671f\u9519\u8bef",
    "\u6211\u7684\u957f\u671f\u9519\u8bef",
)
AUTO_WORD_ACCEPT = ("\u52a0\u5165\u5355\u8bcd", "\u52a0\u5165\u5355\u8bcd\u672c", "/word accept")
AUTO_WORD_DECLINE = (
    "\u4e0d\u52a0\u5165\u5355\u8bcd",
    "\u53d6\u6d88\u52a0\u5165\u5355\u8bcd",
    "/word decline",
)
AUTO_WORD_PATTERN = re.compile(
    r"(?:[\u300c\u201c\"]\s*)?([A-Za-z][A-Za-z'-]{1,40}|[\u30a0-\u30ff\u3400-\u9fff]{1,16}?)"
    r"(?:\s*[\u300d\u201d\"])?\s*(?:\u662f\u4ec0\u4e48\u610f\u601d|\u4ec0\u4e48\u610f\u601d|"
    r"\u542b\u4e49|\u600e\u4e48\u8bfb|\u662f\u4ec0\u4e48\u5355\u8bcd)",
    re.IGNORECASE,
)
WEAKNESS_PATTERN = re.compile(
    r"(?:\u603b\u662f|\u8001\u662f|\u7ecf\u5e38|\u4e00\u76f4)?(?:\u5206\u4e0d\u6e05|\u4e0d\u4f1a|\u8584\u5f31|\u5bb9\u6613\u9519)\s*([\u3040-\u30ff\u3400-\u9fffA-Za-z0-9~\u301c\s\u3001/]{2,80})"
)
REVIEW_PATTERN = re.compile(
    r"(\d+)\s*[.:\uff1a\u3001]?\s*(known|again|\u4e0d\u4f1a|\u4f1a)", re.IGNORECASE
)


class Searcher(Protocol):
    async def retrieve(self, query: str) -> list[SearchResult]: ...


class WordDetails(BaseModel):
    language: str = Field(min_length=1)
    reading: str | None = None
    meaning: str = Field(min_length=1)
    example_sentence: str | None = None
    example_translation: str | None = None


@dataclass(frozen=True)
class LearningReply:
    content: str


class LearningService:
    def __init__(
        self,
        *,
        settings: Settings,
        database: Database,
        repository: LearningRepository,
        ollama: OllamaClient,
        retriever: Searcher | None,
        insight_repository: KnowledgeInsightRepository | None = None,
    ) -> None:
        self.settings = settings
        self.database = database
        self.repository = repository
        self.ollama = ollama
        self.retriever = retriever
        self.insight_repository = insight_repository

    async def try_handle(self, *, user_id: int, text: str) -> LearningReply | None:
        normalized = text.strip()
        if self._equals(normalized, AUTO_WORD_ACCEPT):
            return await self._accept_pending_word(user_id=user_id)
        if self._equals(normalized, AUTO_WORD_DECLINE):
            return self._decline_pending_word(user_id=user_id)
        if self._equals(normalized, PROFILE_SHOW):
            return self._show_profile(user_id=user_id)
        if self._starts_with(normalized, GOAL_PREFIXES):
            return self._update_text_profile(user_id, normalized, GOAL_PREFIXES, "goal")
        if self._starts_with(normalized, LEVEL_PREFIXES):
            return self._update_text_profile(user_id, normalized, LEVEL_PREFIXES, "current_level")
        if self._starts_with(normalized, LANGUAGE_PREFIXES):
            return self._update_text_profile(user_id, normalized, LANGUAGE_PREFIXES, "languages")
        if self._starts_with(normalized, PREFERENCE_PREFIXES):
            return self._update_text_profile(
                user_id, normalized, PREFERENCE_PREFIXES, "preferences"
            )
        if self._starts_with(normalized, DAILY_PREFIXES):
            return self._update_daily_minutes(user_id, normalized)
        if self._starts_with(normalized, WORD_ADD_PREFIXES):
            return await self._add_word(user_id, normalized)
        if self._equals(normalized, WORD_LIST):
            return self._show_wordbook(user_id=user_id)
        if self._equals(normalized, REVIEW_START):
            return self._start_review(user_id=user_id)
        if self._starts_with(normalized, REVIEW_SUBMIT):
            return self._submit_review(user_id=user_id, text=normalized)
        if self._equals(normalized, SUMMARY):
            return self._daily_summary(user_id=user_id)
        if self._equals(normalized, INSIGHT_HISTORY):
            return self._show_insight_history(user_id=user_id)
        if self._equals(normalized, ERROR_TRACKING):
            return self._show_error_tracking(user_id=user_id)
        return None

    @staticmethod
    def _equals(text: str, commands: tuple[str, ...]) -> bool:
        return text.lower() in {command.lower() for command in commands}

    @staticmethod
    def _starts_with(text: str, prefixes: tuple[str, ...]) -> bool:
        lowered = text.lower()
        return any(lowered.startswith(prefix.lower()) for prefix in prefixes)

    def _show_profile(self, *, user_id: int) -> LearningReply:
        with self.database.session() as session:
            profile = self.repository.get_or_create_profile(session, user_id=user_id)
        lines = [
            "Learning profile:",
            f"Languages: {profile.languages}",
            f"Level: {profile.current_level or 'Not set'}",
            f"Goal: {profile.goal or 'Not set'}",
            f"Daily minutes: {profile.daily_minutes or 'Not set'}",
            f"Preferences: {profile.preferences or 'Not set'}",
        ]
        return LearningReply(content="\n".join(lines))

    def _update_text_profile(
        self, user_id: int, text: str, prefixes: tuple[str, ...], field: str
    ) -> LearningReply:
        value = self._value_after_prefix(text, prefixes)
        if not value:
            return LearningReply(content=f"Provide a value after {prefixes[0]}.")
        with self.database.session() as session:
            self.repository.update_profile_field(session, user_id=user_id, field=field, value=value)
            self.repository.add_learning_record(
                session,
                user_id=user_id,
                record_type="profile_updated",
                details={"field": field, "value": value},
            )
        return LearningReply(content="Learning profile updated.")

    def _update_daily_minutes(self, user_id: int, text: str) -> LearningReply:
        raw = self._value_after_prefix(text, DAILY_PREFIXES)
        match = re.search(r"\d+", raw)
        if match is None:
            return LearningReply(content="Provide daily study minutes, for example: /daily 30")
        minutes = min(max(int(match.group()), 1), 600)
        with self.database.session() as session:
            self.repository.update_profile_field(
                session,
                user_id=user_id,
                field="daily_minutes",
                value=minutes,
            )
            self.repository.add_learning_record(
                session,
                user_id=user_id,
                record_type="profile_updated",
                details={"field": "daily_minutes", "value": minutes},
            )
        return LearningReply(content=f"Daily study duration set to {minutes} minutes.")

    async def _add_word(self, user_id: int, text: str) -> LearningReply:
        word = self._value_after_prefix(text, WORD_ADD_PREFIXES)
        if not word:
            return LearningReply(
                content="Use: /word add <word> or add a word after the Chinese command."
            )
        return await self._add_word_value(user_id=user_id, word=word)

    async def _add_word_value(self, *, user_id: int, word: str) -> LearningReply:
        references = await self.retriever.retrieve(word) if self.retriever is not None else []
        source_names = self._source_names(references)
        excerpts = "\n\n".join(
            f"Source: {item.source_name} ({item.location})\nExcerpt: {item.text}"
            for item in references
        )
        prompt = [
            {
                "role": "system",
                "content": (
                    "Return JSON only. Create a compact language-learning word entry. "
                    "Use Chinese for meaning and translation. Do not invent source citations."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Word: {word}\nStudy excerpts:\n{excerpts or 'No local excerpt found.'}"
                ),
            },
        ]
        try:
            payload = await self.ollama.chat_json(prompt, WordDetails.model_json_schema())
            details = WordDetails.model_validate(payload)
        except (OllamaError, ValidationError):
            return LearningReply(content="I could not create the word entry. Please try again.")

        with self.database.session() as session:
            item, created = self.repository.create_or_update_vocabulary(
                session,
                user_id=user_id,
                word=word,
                language=details.language,
                reading=details.reading,
                meaning=details.meaning,
                example_sentence=details.example_sentence,
                example_translation=details.example_translation,
                source_names=source_names,
            )
            self.repository.add_learning_record(
                session,
                user_id=user_id,
                record_type="word_added" if created else "word_updated",
                details={"word": item.word, "language": item.language},
            )
        lines = [
            "Wordbook entry saved." if created else "Wordbook entry updated.",
            f"Word: {word}",
            f"Reading: {details.reading or 'N/A'}",
            f"Meaning: {details.meaning}",
        ]
        if details.example_sentence:
            lines.append(f"Example: {details.example_sentence}")
        if details.example_translation:
            lines.append(f"Translation: {details.example_translation}")
        if source_names:
            lines.append("\u53c2\u8003\u8d44\u6599\uff1a" + "\u3001".join(source_names))
        return LearningReply(content="\n".join(lines))

    async def _accept_pending_word(self, *, user_id: int) -> LearningReply:
        with self.database.session() as session:
            word = self.repository.consume_pending_vocabulary(session, user_id=user_id)
        if not word:
            return LearningReply(
                content="\u6ca1\u6709\u7b49\u5f85\u52a0\u5165\u7684\u5355\u8bcd\u3002"
            )
        return await self._add_word_value(user_id=user_id, word=word)

    def _decline_pending_word(self, *, user_id: int) -> LearningReply:
        with self.database.session() as session:
            cleared = self.repository.clear_pending_vocabulary(session, user_id=user_id)
        message = (
            "\u5df2\u53d6\u6d88\u52a0\u5165\u5355\u8bcd\u672c\u3002"
            if cleared
            else "\u6ca1\u6709\u7b49\u5f85\u52a0\u5165\u7684\u5355\u8bcd\u3002"
        )
        return LearningReply(content=message)

    def offer_auto_word(self, *, user_id: int, text: str) -> str | None:
        candidate = self._detect_unknown_word(text)
        if candidate is None:
            return None
        with self.database.session() as session:
            existing = self.repository.get_vocabulary(session, user_id=user_id, word=candidate)
            if existing is not None:
                return None
            self.repository.set_pending_vocabulary(
                session,
                user_id=user_id,
                word=candidate,
                source_text=text[:1000],
            )
        return (
            f"\u8981\u628a\u201c{candidate}\u201d\u52a0\u5165\u5355\u8bcd\u672c\u5417\uff1f\n"
            "\u56de\u590d\uff1a\u52a0\u5165\u5355\u8bcd  \u6216  \u4e0d\u52a0\u5165\u5355\u8bcd"
        )

    def capture_self_reported_weakness(self, *, user_id: int, text: str) -> None:
        if self.insight_repository is None:
            return
        match = WEAKNESS_PATTERN.search(text)
        if match is None:
            return
        tag = match.group(1).strip(" \u3000\u3002\uff01\uff1f!?\uff0c,\uff1b;")
        if len(tag) < 2:
            return
        with self.database.session() as session:
            self.insight_repository.record_observation(
                session,
                user_id=user_id,
                knowledge_tag=tag,
                source_type="self_report",
                error_category="self_reported_weakness",
                detail=text[:1000],
            )
            self.insight_repository.record_error_event(
                session,
                user_id=user_id,
                knowledge_tag=tag,
                source_type="self_report",
                error_category="self_reported_weakness",
                original_text=text[:1000],
                explanation="????????????",
            )

    @staticmethod
    def _detect_unknown_word(text: str) -> str | None:
        grammar_markers = ("\u8bed\u6cd5", "\u6587\u6cd5", "\u7528\u6cd5", "\u53e5\u578b")
        if any(marker in text.lower() for marker in grammar_markers):
            return None
        match = AUTO_WORD_PATTERN.search(text.strip())
        if match is None:
            return None
        word = match.group(1).strip(" \u3000\u300c\u300d\u201c\u201d\\\"")
        if len(word) < 2:
            return None
        if re.fullmatch(r"[\u3040-\u309f]+", word):
            return None
        return word

    def _show_wordbook(self, *, user_id: int) -> LearningReply:
        now = self._utc_now()
        with self.database.session() as session:
            items = self.repository.list_vocabulary(session, user_id=user_id)
        if not items:
            return LearningReply(content="Your local wordbook is empty. Use: /word add <word>")
        lines = ["Recent wordbook entries:"]
        for item in items:
            due_label = "due" if item.due_at <= now else "scheduled"
            lines.append(f"- {item.word} ({item.reading or 'N/A'}): {item.meaning} [{due_label}]")
        return LearningReply(content="\n".join(lines))

    def _start_review(self, *, user_id: int) -> LearningReply:
        now = self._utc_now()
        with self.database.session() as session:
            active = self.repository.get_active_review_session(session, user_id=user_id)
            if active is not None:
                words = self.repository.vocabulary_by_ids(
                    session, json.loads(active.vocabulary_ids_json)
                )
                return LearningReply(content=self._format_review(words, existing=True))
            words = self.repository.due_vocabulary(
                session,
                user_id=user_id,
                now=now,
                limit=self.settings.review_batch_size,
            )
            if not words:
                return LearningReply(
                    content="No vocabulary is due right now. Add words or study again later."
                )
            self.repository.create_review_session(
                session,
                session_id=str(uuid.uuid4()),
                user_id=user_id,
                vocabulary_ids=[item.id for item in words],
            )
        return LearningReply(content=self._format_review(list(words), existing=False))

    def _submit_review(self, *, user_id: int, text: str) -> LearningReply:
        outcomes = self._parse_review_outcomes(text)
        if not outcomes:
            return LearningReply(content="Use: /review-answer 1:known, 2:again")
        now = self._utc_now()
        with self.database.session() as session:
            review_session = self.repository.get_active_review_session(session, user_id=user_id)
            if review_session is None:
                return LearningReply(
                    content="There is no active vocabulary review. Start with: /review"
                )
            vocabulary_ids = json.loads(review_session.vocabulary_ids_json)
            required = set(range(1, len(vocabulary_ids) + 1))
            missing = sorted(required - set(outcomes))
            if missing:
                return LearningReply(
                    content="Submit every rating. Missing: "
                    + ", ".join(str(value) for value in missing)
                )
            items = self.repository.vocabulary_by_ids(session, vocabulary_ids)
            known_count = 0
            lines = ["Vocabulary review complete:"]
            for index, item in enumerate(items, start=1):
                outcome = outcomes[index]
                if outcome == "known":
                    known_count += 1
                review = self.repository.record_vocabulary_review(
                    session,
                    review_session=review_session,
                    item=item,
                    outcome=outcome,
                    now=now,
                )
                lines.append(
                    f"{index}. {item.word}: {outcome}; "
                    f"next review in {review.interval_days} day(s)."
                )
            self.repository.complete_review_session(session, review_session)
            self.repository.add_learning_record(
                session,
                user_id=user_id,
                record_type="vocabulary_review",
                details={"known": known_count, "total": len(items)},
            )
        lines.insert(1, f"Known: {known_count}/{len(vocabulary_ids)}")
        return LearningReply(content="\n".join(lines))

    def _show_insight_history(self, *, user_id: int) -> LearningReply:
        if self.insight_repository is None:
            return LearningReply(
                content="\u6682\u65e0\u9519\u8bef\u77e5\u8bc6\u70b9\u8bb0\u5f55\u529f\u80fd\u3002"
            )
        with self.database.session() as session:
            items = self.insight_repository.recent_observations(session, user_id=user_id)
        if not items:
            return LearningReply(
                content="\u8fd8\u6ca1\u6709\u7d2f\u79ef\u7684\u9519\u8bef\u77e5\u8bc6\u70b9\u3002"
            )
        source_labels = {
            "quiz": "\u6d4b\u9a8c",
            "writing": "\u4f5c\u6587",
            "conversation": "\u4f1a\u8bdd",
            "homework": "\u4f5c\u4e1a",
            "self_report": "\u4e3b\u52a8\u8bf4\u660e",
        }
        lines = ["\u9519\u8bef\u77e5\u8bc6\u70b9\u8bb0\u5f55\uff1a"]
        for item in items:
            source = source_labels.get(item.source_type, item.source_type)
            lines.append(
                f"\u2022 {item.knowledge_tag}\uff1a{source}\u53d1\u73b0 "
                f"{item.observation_count} \u6b21"
            )
        return LearningReply(content="\n".join(lines))

    def _show_error_tracking(self, *, user_id: int) -> LearningReply:
        if self.insight_repository is None:
            return LearningReply(
                content="\u5f53\u524d\u672a\u542f\u7528\u957f\u671f\u9519\u8bef\u8ffd\u8e2a\u3002"
            )
        with self.database.session() as session:
            items = self.insight_repository.error_tracking(session, user_id=user_id, limit=8)
        if not items:
            return LearningReply(
                content=(
                    "\u8fd8\u6ca1\u6709\u8db3\u591f\u7684\u4f5c\u6587\u3001"
                    "\u56fe\u7247\u4f5c\u4e1a\u6216\u9519\u9898\u9519\u8bef\u8bb0\u5f55\u3002"
                )
            )

        lines = ["\u957f\u671f\u9519\u8bef\u8ffd\u8e2a\uff1a"]
        for index, item in enumerate(items, start=1):
            tag = str(item["knowledge_tag"])
            total = int(item["total_count"])
            unresolved = int(item["unresolved_count"])
            mastery = float(item["mastery_score"])
            source_counts = item["source_counts"]
            assert isinstance(source_counts, dict)
            source_text = "\u3001".join(
                (
                    f"{self.insight_repository.SOURCE_LABELS.get(str(source), str(source))}"
                    f"{count}\u6b21"
                )
                for source, count in sorted(source_counts.items())
            ) or "\u6682\u65e0\u6765\u6e90"
            last_error_at = item["last_error_at"]
            last_date = last_error_at.date() if hasattr(last_error_at, "date") else last_error_at
            lines.extend(
                [
                    "",
                    f"{index}. {tag}",
                    (
                        f"\u51fa\u73b0\u603b\u6b21\u6570\uff1a{total} \u6b21\uff1b"
                        f"\u672a\u89e3\u51b3\uff1a{unresolved} \u6b21"
                    ),
                    f"\u6765\u6e90\uff1a{source_text}",
                    f"\u6700\u8fd1\u51fa\u73b0\uff1a{last_date}",
                    f"\u5f53\u524d\u638c\u63e1\u5ea6\uff1a{mastery:.0%}\uff1b\u72b6\u6001\uff1a{item['status']}",
                ]
            )
        focus = items[0]
        if int(focus["unresolved_count"]) >= 2:
            lines.extend(
                [
                    "",
                    f"\u5f3a\u5316\u5efa\u8bae\uff1a\u4f60\u6700\u8fd1\u53cd\u590d\u51fa\u73b0\u201c{focus['knowledge_tag']}\u201d\u7684\u95ee\u9898\u3002",
                    (
                        "\u5efa\u8bae\u5b89\u6392\uff1a1\u9053\u57fa\u7840\u8fa8\u6790\u9898\u3001"
                        "\u6bcf\u65e5\u586b\u7a7a\u9898\u3001\u9020\u53e5\u9898\uff0c"
                        "\u5e76\u5728\u4e0b\u4e00\u6b21\u4f5c\u6587\u6216\u4f1a\u8bdd\u4e2d"
                        "\u91cd\u70b9\u68c0\u67e5\u8fd9\u4e2a\u77e5\u8bc6\u70b9\u3002"
                    ),
                    (
                        "\u53d1\u9001\u201c\u518d\u7ec3\u9519\u9898 3\u9053\u201d"
                        "\u53ef\u4ee5\u7acb\u5373\u5f00\u59cb\u9519\u9898\u5f3a\u5316\u3002"
                    ),
                ]
            )
        return LearningReply(content="\n".join(lines))

    def _daily_summary(self, *, user_id: int) -> LearningReply:
        day = self._utc_now().date().isoformat()
        with self.database.session() as session:
            stats = self.repository.daily_stats(session, user_id=user_id, day=day)
            profile = self.repository.get_or_create_profile(session, user_id=user_id)
        quiz_attempts = int(stats["quiz_attempts"])
        quiz_correct = int(stats["quiz_correct"])
        accuracy = f"{quiz_correct / quiz_attempts:.0%}" if quiz_attempts else "N/A"
        weak_points = stats["weak_points"]
        weak_text = (
            ", ".join(point.knowledge_tag for point in weak_points) if weak_points else "None yet"
        )
        lines = [
            "Today's learning summary:",
            f"Messages: {stats['messages']}",
            f"Quiz answers: {quiz_attempts}; accuracy: {accuracy}",
            f"Vocabulary reviews: {stats['reviews']}",
            f"New wordbook entries: {stats['new_words']}",
            f"Weak points: {weak_text}",
        ]
        if profile.goal:
            lines.append(f"Goal reminder: {profile.goal}")
        if profile.daily_minutes:
            lines.append(f"Daily target: {profile.daily_minutes} minutes")
        return LearningReply(content="\n".join(lines))

    @staticmethod
    def _utc_now() -> datetime:
        """SQLite returns naive datetime values, so review comparisons use naive UTC."""
        return datetime.now(UTC).replace(tzinfo=None)

    @staticmethod
    def _utc_now() -> datetime:
        """SQLite returns naive datetime values, so review comparisons use naive UTC."""
        return datetime.now(UTC).replace(tzinfo=None)

    @staticmethod
    def _value_after_prefix(text: str, prefixes: tuple[str, ...]) -> str:
        lowered = text.lower()
        for prefix in prefixes:
            if lowered.startswith(prefix.lower()):
                return text[len(prefix) :].strip(" :\uff1a")
        return ""

    @staticmethod
    def _source_names(references: list[SearchResult]) -> list[str]:
        names: list[str] = []
        for item in references:
            if item.source_name not in names:
                names.append(item.source_name)
        return names

    @staticmethod
    def _format_review(words, *, existing: bool) -> str:
        headline = (
            "Continue active vocabulary review:" if existing else "Vocabulary due for review:"
        )
        lines = [headline]
        for index, item in enumerate(words, start=1):
            lines.append(f"{index}. {item.word} ({item.reading or 'N/A'}) - recall its meaning.")
        lines.append("Rate all words with: /review-answer 1:known, 2:again")
        return "\n".join(lines)

    @staticmethod
    def _parse_review_outcomes(text: str) -> dict[int, str]:
        payload = text
        for prefix in REVIEW_SUBMIT:
            if payload.lower().startswith(prefix.lower()):
                payload = payload[len(prefix) :]
                break
        mapping = {"known": "known", "again": "again", "\u4f1a": "known", "\u4e0d\u4f1a": "again"}
        return {
            int(number): mapping[outcome.lower()]
            for number, outcome in REVIEW_PATTERN.findall(payload)
        }
