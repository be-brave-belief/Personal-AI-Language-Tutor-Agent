# Quiz Quality Agent and Quality Control

Every generated quiz, reading quiz, and wrong-question reinforcement quiz now passes an independent local quality gate before it is saved or shown.

## Checks

The gate checks:

- requested question count after selection
- empty or duplicated question text
- choice questions have exactly four non-empty, non-duplicated options
- choice answer is a valid A, B, C, or D
- open questions have accepted answers
- fill-blank questions contain an explicit blank marker
- answer leakage in the question stem
- explanations are long enough to support review

A quiz is saved only when its quality status is `approved`. Rejected output is not placed into the active quiz and cannot be answered accidentally.

## Review record

Approved quality reports are saved locally in SQLite:

- table: `quiz_quality_reviews`
- score: 0-100
- status: `approved`, `needs_review`, or `rejected`
- issue details as JSON
- check timestamp

The report is also shown in the plain-text quiz header, for example:

```text
题目质检：通过（质量分 100/100）
```

## Scope

The same gate is used by:

- `/quiz`
- reading comprehension generation
- wrong-question reinforcement (`/retry` or `再练错题`)

No additional model is downloaded. The quality gate is deterministic and runs locally before persistence, so it works with the existing Ollama setup and does not send quiz data to a cloud service.
