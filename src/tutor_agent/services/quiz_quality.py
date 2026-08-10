# ruff: noqa: E501
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol


class QuizQuestionLike(Protocol):
    question_type: str
    question: str
    options: list[str]
    correct_answer: str
    accepted_answers: list[str]
    explanation: str


@dataclass(frozen=True)
class QualityIssue:
    code: str
    message: str
    severity: str = "warning"


@dataclass(frozen=True)
class QuizQualityReport:
    score: int
    status: str
    issues: tuple[QualityIssue, ...]

    @property
    def accepted(self) -> bool:
        return self.status == "approved"

    @property
    def issue_messages(self) -> list[str]:
        return [issue.message for issue in self.issues]


class QuizQualityAgent:
    """Independent deterministic gate for model-generated learning questions."""

    _LEAKAGE_PATTERN = re.compile(
        r"(?:\u6b63\u786e\u7b54\u6848|\u53c2\u8003\u7b54\u6848|"
        r"(?:answer|\u7b54\u6848)\s*[:\uff1a])",
        re.IGNORECASE,
    )
    def inspect(
        self,
        questions: Iterable[QuizQuestionLike],
        *,
        requested_count: int | None = None,
    ) -> QuizQualityReport:
        items = list(questions)
        issues: list[QualityIssue] = []
        score = 100

        if requested_count is not None and len(items) != requested_count:
            issues.append(
                QualityIssue(
                    "question_count_mismatch",
                    (
                        f"\u9898\u76ee\u6570\u91cf\u4e0e\u8bf7\u6c42\u4e0d\u4e00\u81f4\uff1a\u9700\u8981 "
                        f"{requested_count} \u9898\uff0c\u5b9e\u9645 {len(items)} \u9898\u3002"
                    ),
                    "critical",
                )
            )
            score -= 40
        if not items:
            issues.append(
                QualityIssue("empty_quiz", "\u6ca1\u6709\u53ef\u7528\u9898\u76ee\u3002", "critical")
            )
            return QuizQualityReport(0, "rejected", tuple(issues))

        seen_questions: set[str] = set()
        for index, item in enumerate(items, start=1):
            question_text = self._normalize(item.question)
            if not question_text:
                issues.append(
                    QualityIssue(
                        "empty_question",
                        f"\u7b2c {index} \u9898\u9898\u5e72\u4e3a\u7a7a\u3002",
                        "critical",
                    )
                )
                score -= 40
                continue
            if question_text in seen_questions:
                issues.append(
                    QualityIssue(
                        "duplicate_question",
                        (
                            f"\u7b2c {index} \u9898\u4e0e\u524d\u9762\u7684\u9898\u76ee\u91cd\u590d\uff0c"
                            "\u4e0d\u80fd\u6709\u6548\u68c0\u9a8c\u77e5\u8bc6\u70b9\u3002"
                        ),
                        "critical",
                    )
                )
                score -= 30
            seen_questions.add(question_text)

            if len(item.question.strip()) < 4:
                issues.append(
                    QualityIssue(
                        "short_question",
                        (
                            f"\u7b2c {index} \u9898\u9898\u5e72\u8fc7\u77ed\uff0c"
                            "\u5b66\u4e60\u76ee\u6807\u4e0d\u6e05\u6670\u3002"
                        ),
                        "warning",
                    )
                )
                score -= 5
            if len(item.explanation.strip()) < 6:
                issues.append(
                    QualityIssue(
                        "weak_explanation",
                        (
                            f"\u7b2c {index} \u9898\u8bb2\u89e3\u8fc7\u77ed\uff0c"
                            "\u65e0\u6cd5\u652f\u6301\u590d\u4e60\u3002"
                        ),
                        "error",
                    )
                )
                score -= 15
            if self._LEAKAGE_PATTERN.search(item.question):
                issues.append(
                    QualityIssue(
                        "answer_leakage",
                        (
                            f"\u7b2c {index} \u9898\u9898\u5e72\u5305\u542b\u7b54\u6848\u63d0\u793a\uff0c"
                            "\u53ef\u80fd\u6cc4\u9732\u7b54\u6848\u3002"
                        ),
                        "critical",
                    )
                )
                score -= 35

            if item.question_type == "choice":
                score += self._inspect_choice(item, index, issues)
            else:
                score += self._inspect_open_question(item, index, issues)

        score = max(0, min(100, score))
        has_critical = any(issue.severity == "critical" for issue in issues)
        has_error = any(issue.severity == "error" for issue in issues)
        if score >= 80 and not has_critical and not has_error:
            status = "approved"
        elif score >= 65 and not has_critical:
            status = "needs_review"
        else:
            status = "rejected"
        return QuizQualityReport(score, status, tuple(issues))

    def _inspect_choice(self, item, index: int, issues: list[QualityIssue]) -> int:
        penalty = 0
        options = [self._clean_option(option) for option in item.options]
        normalized_options = [self._normalize(option) for option in options]
        if len(options) != 4:
            issues.append(
                QualityIssue(
                    "choice_option_count",
                    (
                        f"\u7b2c {index} \u9898\u5fc5\u987b\u6709\u4e14\u53ea\u6709 4 \u4e2a\u9009\u9879\u3002"
                    ),
                    "critical",
                )
            )
            penalty -= 35
        if any(not option for option in options):
            issues.append(
                QualityIssue(
                    "empty_choice_option",
                    f"\u7b2c {index} \u9898\u5b58\u5728\u7a7a\u9009\u9879\u3002",
                    "critical",
                )
            )
            penalty -= 25
        non_empty = [option for option in normalized_options if option]
        if len(non_empty) != len(set(non_empty)):
            issues.append(
                QualityIssue(
                    "duplicate_choice_option",
                    (
                        f"\u7b2c {index} \u9898\u5b58\u5728\u91cd\u590d\u9009\u9879\uff0c"
                        "\u65e0\u6cd5\u5f62\u6210\u552f\u4e00\u7b54\u6848\u3002"
                    ),
                    "critical",
                )
            )
            penalty -= 35
        correct_index = self._choice_index(item.correct_answer)
        if correct_index is None or correct_index >= len(options):
            issues.append(
                QualityIssue(
                    "invalid_choice_answer",
                    (
                        f"\u7b2c {index} \u9898\u7684\u6b63\u786e\u9009\u9879\u4e0d\u662f\u6709\u6548\u7684 "
                        "A\u3001B\u3001C \u6216 D\u3002"
                    ),
                    "critical",
                )
            )
            penalty -= 35
        elif not options[correct_index]:
            penalty -= 20
        return penalty

    def _inspect_open_question(self, item, index: int, issues: list[QualityIssue]) -> int:
        penalty = 0
        accepted = [self._normalize(answer) for answer in item.accepted_answers if answer.strip()]
        if not accepted:
            issues.append(
                QualityIssue(
                    "missing_accepted_answer",
                    (
                        f"\u7b2c {index} \u9898\u6ca1\u6709\u53ef\u5224\u5b9a\u7684\u53c2\u8003\u7b54\u6848\u3002"
                    ),
                    "critical",
                )
            )
            penalty -= 35
        elif len(accepted) != len(set(accepted)):
            issues.append(
                QualityIssue(
                    "duplicate_accepted_answer",
                    (
                        f"\u7b2c {index} \u9898\u5b58\u5728\u91cd\u590d\u7684\u53ef\u63a5\u53d7\u7b54\u6848\u3002"
                    ),
                    "warning",
                )
            )
            penalty -= 5
        answer_text = self._normalize(item.correct_answer)
        if answer_text and answer_text in self._normalize(item.question):
            issues.append(
                QualityIssue(
                    "answer_in_question",
                    (
                        f"\u7b2c {index} \u9898\u9898\u5e72\u7591\u4f3c\u76f4\u63a5\u5305\u542b"
                        "\u53c2\u8003\u7b54\u6848\u3002"
                    ),
                    "critical",
                )
            )
            penalty -= 35
        if item.question_type == "fill_blank" and not re.search(
            r"_{2,}|\uff08\s*\uff09|\(\s*\)", item.question
        ):
            issues.append(
                QualityIssue(
                    "missing_blank_marker",
                    (
                        f"\u7b2c {index} \u9898\u662f\u586b\u7a7a\u9898\uff0c"
                        "\u4f46\u9898\u5e72\u6ca1\u6709\u660e\u786e\u7a7a\u683c\u3002"
                    ),
                    "error",
                )
            )
            penalty -= 20
        return penalty

    @staticmethod
    def _normalize(value: str) -> str:
        normalized = re.sub(r"\s+", "", value).casefold()
        return re.sub(r"^[\u3002\uff01\uff1f!?.,\uff0c]+|[\u3002\uff01\uff1f!?.,\uff0c]+$", "", normalized)

    @staticmethod
    def _clean_option(value: str) -> str:
        return re.sub(r"^[A-Da-d]\s*[.?:?)?]\s*", "", value).strip()

    @staticmethod
    def _choice_index(value: str) -> int | None:
        normalized = re.sub(r"[.\u3002:\uff1a\u3001)]+$", "", value.strip().upper())
        return ord(normalized) - ord("A") if normalized in {"A", "B", "C", "D"} else None
