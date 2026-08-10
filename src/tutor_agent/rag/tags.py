from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


class KnowledgeTags(BaseModel):
    """Document and chunk metadata used for transparent RAG filtering."""

    language: str | None = None
    course: str | None = None
    level: str | None = None
    lesson: str | None = None
    content_type: str | None = None
    topics: list[str] = Field(default_factory=list, max_length=12)

    @field_validator("language", "course", "level", "lesson", "content_type", mode="before")
    @classmethod
    def normalize_optional_text(cls, value: object) -> str | None:
        text = str(value or "").strip()
        return text[:255] if text else None

    @field_validator("topics", mode="before")
    @classmethod
    def normalize_topics(cls, value: object) -> list[str]:
        values = value if isinstance(value, list) else []
        result: list[str] = []
        for item in values:
            text = str(item).strip()[:120]
            if text and text not in result:
                result.append(text)
        return result

    def payload(self) -> dict[str, object]:
        return {
            key: value
            for key, value in self.model_dump().items()
            if value not in (None, "", [])
        }

    def merge_override(self, override: KnowledgeTags | None) -> KnowledgeTags:
        if override is None:
            return self
        values = self.model_dump()
        for field in ("language", "course", "level", "lesson", "content_type"):
            if getattr(override, field):
                values[field] = getattr(override, field)
        if override.topics:
            values["topics"] = override.topics
        return KnowledgeTags.model_validate(values)


_LEVEL_PATTERN = re.compile(r"\bN([1-5])\b", re.IGNORECASE)
_LESSON_PATTERN = re.compile(
    r"(?:\u7b2c\s*)?(\d{1,3})\s*(?:\u8bfe|\u8ab2)|lesson\s*(\d{1,3})",
    re.IGNORECASE,
)
_TOPIC_PATTERN = re.compile(r"[~\u301c]([\u3040-\u30ff\u3400-\u9fff]{2,20})")


def infer_document_tags(*, path: Path, text: str) -> KnowledgeTags:
    source = f"{path.stem}\n{text[:6000]}".lower()
    language = _infer_language(source)
    level = _infer_level(source)
    content_type = _infer_content_type(source)
    lesson = _infer_lesson(source)
    course = _clean_course_name(path.stem)
    topics = _infer_topics(text[:6000])
    return KnowledgeTags(
        language=language,
        course=course,
        level=level,
        lesson=lesson,
        content_type=content_type,
        topics=topics,
    )


def infer_chunk_tags(*, document_tags: KnowledgeTags, text: str) -> KnowledgeTags:
    local = infer_document_tags(path=Path(document_tags.course or "document"), text=text)
    values = document_tags.model_dump()
    for field in ("lesson", "content_type"):
        if getattr(local, field):
            values[field] = getattr(local, field)
    if local.topics:
        values["topics"] = local.topics
    return KnowledgeTags.model_validate(values)


def infer_query_filters(query: str) -> dict[str, str]:
    source = query.lower()
    tags = KnowledgeTags(
        language=_infer_language(source),
        level=_infer_level(source),
        lesson=_infer_lesson(source),
        content_type=_infer_content_type(source),
    )
    return {
        key: str(value)
        for key, value in tags.model_dump().items()
        if key in {"language", "level", "lesson", "content_type"} and value
    }


def extract_query_terms(query: str) -> list[str]:
    terms = re.findall(r"[a-z]{2,}|[\u3040-\u30ff]{2,}|[\u3400-\u9fff]{2,}", query.lower())
    stop_words = {
        "\u4ec0\u4e48",
        "\u600e\u4e48",
        "\u7528\u6cd5",
        "\u8bed\u6cd5",
        "\u8bf7\u95ee",
        "\u89e3\u91ca",
        "\u4e00\u4e0b",
        "\u65e5\u8bed",
        "\u65e5\u672c\u8bed",
        "meaning",
        "grammar",
        "explain",
        "usage",
    }
    return [term for term in terms if term not in stop_words]


def _infer_language(source: str) -> str | None:
    japanese_markers = ("\u65e5\u8bed", "\u65e5\u672c\u8bed", "\u6587\u6cd5", "\u65e5\u672c")
    if any(token in source for token in japanese_markers):
        return "ja"
    if re.search(r"[\u3040-\u30ff]", source):
        return "ja"
    if any(token in source for token in ("english", "\u82f1\u8bed")):
        return "en"
    if any(token in source for token in ("\u4e2d\u6587", "\u6c49\u8bed")):
        return "zh"
    return None


def _infer_level(source: str) -> str | None:
    match = _LEVEL_PATTERN.search(source)
    if match:
        return f"N{match.group(1)}"
    if "\u521d\u7ea7" in source:
        return "beginner"
    if "\u4e2d\u7ea7" in source:
        return "intermediate"
    if "\u9ad8\u7ea7" in source:
        return "advanced"
    return None


def _infer_lesson(source: str) -> str | None:
    match = _LESSON_PATTERN.search(source)
    if not match:
        return None
    number = match.group(1) or match.group(2)
    return f"\u7b2c {number} \u8bfe"


def _infer_content_type(source: str) -> str | None:
    categories = {
        "grammar": ("\u8bed\u6cd5", "\u6587\u6cd5", "grammar"),
        "vocabulary": ("\u8bcd\u6c47", "\u5355\u8bcd", "\u8bcd\u5f59", "vocabulary"),
        "reading": ("\u9605\u8bfb", "\u8bfb\u89e3", "reading"),
        "writing": ("\u4f5c\u6587", "\u5199\u4f5c", "writing"),
        "exercise": ("\u7ec3\u4e60", "\u6d4b\u8bd5", "\u4e60\u9898", "exercise", "quiz"),
    }
    for category, markers in categories.items():
        if any(marker in source for marker in markers):
            return category
    return None


def _infer_topics(text: str) -> list[str]:
    topics: list[str] = []
    for match in _TOPIC_PATTERN.finditer(text):
        topic = match.group(1).strip()
        if topic and topic not in topics:
            topics.append(topic)
        if len(topics) >= 8:
            break
    return topics


def _clean_course_name(stem: str) -> str | None:
    cleaned = re.sub(r"[_-]+", " ", stem).strip()
    return cleaned[:255] or None



def format_source_label(source_name: str, location: str, tags: dict[str, object]) -> str:
    """Show source location with the lesson when structured metadata is available."""
    lesson = str(tags.get("lesson") or "").strip()
    course = str(tags.get("course") or "").strip()
    details: list[str] = []
    if course and course.lower() not in source_name.lower():
        details.append(course)
    if lesson:
        details.append(lesson)
    if location:
        details.append(location)
    if not details:
        return source_name
    if not lesson and not course:
        return f"{source_name} ({location})"
    return f"{source_name}\uff08{'\uff0c'.join(details)}\uff09"
