# Long-term Error Tracking

This phase adds a durable error trail for three learning workflows:

- Japanese composition feedback (`/write`, `????`)
- Image OCR/homework feedback
- Quiz mistakes and wrong-question retries

## What is stored

The SQLite table `knowledge_error_events` keeps one concrete piece of evidence:

- learner/user id
- normalized knowledge tag
- source type and source id
- original answer or sentence
- corrected/reference answer
- explanation and error category
- resolved state and timestamps

The existing `knowledge_observations` table remains the aggregated compatibility layer, while `knowledge_state` continues to store mastery and accuracy.

Uncertain image recognition is intentionally excluded. A homework item is tracked only when its verdict is exactly `incorrect`.

## View the report in Feishu

Send one of these plain-text commands in the private chat:

```text
/learning-errors
/errors
????
????
```

The report shows total occurrences, unresolved occurrences, source distribution, latest date, mastery and status. When a weakness repeats at least twice, the agent also suggests a reinforcement sequence.

## Resolution behavior

When a wrong-question retry is answered correctly, matching unresolved events are marked resolved. A retry answered incorrectly creates another concrete event, preserving the repeated-error history.

## Local data and migration

No cloud storage is added. On startup `Database.create_all()` creates the new table in the existing SQLite database. Existing records remain untouched; new events are collected from the next writing, homework and quiz actions onward.
