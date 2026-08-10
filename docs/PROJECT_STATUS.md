# Project Status

Last updated: 2026-08-10
Runtime: Python 3.13, uv, local Ollama, FastAPI, SQLite, Qdrant, Feishu private chat

## Implemented

- Feishu long-connection private-chat bot with idempotent event handling
- Local Ollama tutoring for Chinese, English and Japanese study
- SQLite conversations, profiles, vocabulary, plans, reminders and learning records
- Local RAG ingestion, structured metadata and local-first retrieval
- Web-research fallback with source labels when local RAG is insufficient
- Quiz generation, answer submission, semantic grading and wrong-question review
- Choice, fill-blank, translation, sentence and reading-comprehension exercises
- Adaptive difficulty and adaptive wrong-question reinforcement
- Quiz quality gate: duplicate detection, answerability, option validation and answer-leakage checks
- Writing feedback, image OCR/homework grading and long-term error tracking
- Japanese text conversation coaching
- Automatic vocabulary collection and confirmed weakness observations
- Study plans, daily tasks, progress tracking, reminders and Feishu cards

## Current local data

- SQLite database: `data/tutor.db`
- Source documents: `data/knowledge/`
- Qdrant local index: `data/qdrant/`
- Secrets: `.env` (never commit)

## Current constraints

- The computer, Ollama and the API must be running for the local bot to answer.
- The first release is local-first; no cloud model is required.
- Voice, speech recognition and multi-language package architecture are intentionally not enabled.
- Existing historical aggregate records are retained. Concrete error-event evidence is collected from new or retried work after this feature is enabled.

## Verification

The latest verification on 2026-08-10 completed with 71 tests passing, Ruff passing and `compileall` passing.
