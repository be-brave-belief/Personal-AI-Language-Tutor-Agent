# Phase 4: Learning Profile, Wordbook, Spaced Review, and Daily Summary

Phase 4 stores the learner profile, vocabulary records, review schedule, and daily learning activity in the local SQLite database.

## Profile commands

```text
/profile
/goal Pass JLPT N2 in three months
/level JLPT N3
/languages Japanese, English
/daily 30
/preference Explain grammar in Chinese with examples
```

Chinese aliases are available for the same actions:

```text
学习档案
设置目标 三个月内通过 JLPT N2
设置水平 JLPT N3
设置学习语言 日语、英语
设置每日时长 30
设置偏好 中文讲解，例句优先
```

## Wordbook commands

Add a word from a conversation or a textbook:

```text
/word add 疲れる
```

or:

```text
加入单词本 疲れる
```

The bot retrieves relevant local material when available and creates a local entry with meaning, reading, and example sentence. List recent entries:

```text
/words
```

or:

```text
单词本
```

## Spaced-review commands

Start a due-word review session:

```text
/review
```

or:

```text
复习单词
```

The first implementation uses self-rating: after recalling each item, submit every rating in one message.

```text
/review-answer 1:known, 2:again, 3:known
```

Chinese ratings work as well:

```text
提交复习 1:会, 2:不会, 3:会
```

`known` increases the next review interval (1, 3, 7, ... days, capped at 60); `again` resets the interval to one day.

## Daily summary

```text
/summary
```

or:

```text
今日学习总结
```

The summary reports today\'s message count, quiz accuracy, vocabulary review count, new words, weak quiz topics, and saved goal.

## Local tables

The application creates these tables on startup after the Phase 4 update:

- `user_profiles`
- `vocabulary_items`
- `review_sessions`
- `vocabulary_reviews`
- `learning_records`

Existing RAG, quiz, wrong-question, and conversation data remain unchanged.