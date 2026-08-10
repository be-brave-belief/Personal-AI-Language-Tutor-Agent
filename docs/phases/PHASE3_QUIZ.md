# Phase 3: RAG Quiz, Automatic Grading, and Wrong-Question Book

Phase 3 extends the local language tutor with RAG-grounded multiple-choice quizzes. Questions are generated after retrieving relevant local study materials whenever possible.

## Feishu commands

Start a quiz with a topic and question count from 1 to 10:

```text
/quiz te iru 5
```

Chinese command aliases also work:

```text
出题 〜ている 5
测验 〜ている 5
```

The bot returns numbered A-D questions. Submit every answer in one message:

```text
/answer 1:B, 2:A, 3:D, 4:C, 5:B
```

Chinese alias:

```text
提交答案 1:B, 2:A, 3:D, 4:C, 5:B
```

The bot grades all answers, explains each result, and persists attempts locally. Wrong answers are automatically added to the wrong-question book. View the ten most recent entries with:

```text
/wrong
```

or:

```text
错题
```

## Local persistence

The application creates these SQLite tables when it starts after the Phase 3 update:

- `quizzes`: active and completed quiz definitions;
- `quiz_attempts`: every submitted answer and grading result;
- `wrong_questions`: incorrect answers and explanations;
- `knowledge_state`: per-topic correct/incorrect counts and mastery score.

## Notes

- A new quiz becomes the current active quiz for answer submission. Submit the complete answer set before starting the next quiz.
- Questions prefer retrieved materials from the local RAG library. The bot lists the source filenames in the quiz response when retrieval found relevant passages.
- Phase 3 currently uses multiple-choice questions so grading is deterministic. Translation, sentence-writing, and spoken-answer grading are planned future extensions.