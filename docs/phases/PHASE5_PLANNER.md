# Phase 5: Learning Plans, Today Tasks, and Progress Tracking

Phase 5 creates a persistent learning plan from the saved profile and local RAG material. It then creates a task list for the current day from the plan, due vocabulary, wrong questions, and weak quiz topics.

## Create a plan

Set a profile goal first, then create a plan. The default duration is 12 weeks when omitted.

```text
/goal Pass JLPT N2 in three months
/plan 12 weeks
```

You can specify the goal inline:

```text
/plan Pass JLPT N2 in three months 12 weeks
```

Chinese commands also work:

```text
设置目标 三个月内通过 JLPT N2
生成学习计划 12周
```

Each new plan archives the previous active plan. The plan stores a concise overview and weekly focus/milestone entries locally.

## Today tasks

```text
/today
```

or:

```text
今日任务
```

The first request each day creates persistent tasks for that date. It always includes the current weekly focus and may add tasks for:

- due vocabulary review;
- recent wrong questions;
- currently weak quiz topics.

Complete a task by its displayed numeric ID:

```text
/task done 12
```

or:

```text
完成任务 12
```

## Progress

```text
/progress
```

or:

```text
学习进度
```

The response includes current week, all stored task completion, today's completion, due vocabulary, and weak topics.

## Local persistence

The Phase 5 update adds these local SQLite tables on application startup:

- `learning_plans`
- `study_tasks`

Existing RAG, quiz, wrong-question, wordbook, profile, and review records remain unchanged.

## Current boundary

Phase 5 creates tasks only when you ask for `今日任务` or `/today`. It does not yet push messages on a schedule. Scheduled proactive reminders are the next phase.