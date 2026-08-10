from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import delete, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from tutor_agent.db import (
    Conversation,
    ConversationCoachSession,
    HomeworkSubmission,
    KnowledgeErrorEvent,
    KnowledgeItem,
    KnowledgeMetadata,
    KnowledgeObservation,
    KnowledgeState,
    LearningPlan,
    LearningRecord,
    Message,
    PendingVocabulary,
    PendingWebSearch,
    ProcessedEvent,
    Quiz,
    QuizAttempt,
    QuizQualityReview,
    ReminderSetting,
    ReviewSession,
    StudyTask,
    User,
    UserProfile,
    VocabularyItem,
    VocabularyReview,
    WritingSubmission,
    WrongQuestion,
    WrongQuestionReview,
)


class TutorRepository:
    """SQLite persistence operations used by the tutor application."""

    def record_event_once(self, session: Session, *, event_id: str, message_id: str) -> bool:
        existing = session.scalar(
            select(ProcessedEvent.id).where(
                or_(ProcessedEvent.event_id == event_id, ProcessedEvent.message_id == message_id)
            )
        )
        if existing is not None:
            return False
        try:
            with session.begin_nested():
                session.add(ProcessedEvent(event_id=event_id, message_id=message_id))
                session.flush()
            return True
        except IntegrityError:
            return False

    def get_or_create_user(
        self, session: Session, *, open_id: str, display_name: str | None = None
    ) -> User:
        user = session.scalar(select(User).where(User.feishu_open_id == open_id))
        if user is None:
            user = User(feishu_open_id=open_id, display_name=display_name)
            session.add(user)
            session.flush()
        elif display_name and user.display_name != display_name:
            user.display_name = display_name
        return user

    def get_user(self, session: Session, *, user_id: int) -> User | None:
        return session.get(User, user_id)

    def get_user_by_open_id(self, session: Session, *, open_id: str) -> User | None:
        return session.scalar(select(User).where(User.feishu_open_id == open_id))

    def get_or_create_conversation(
        self, session: Session, *, user: User, chat_id: str
    ) -> Conversation:
        conversation = session.scalar(
            select(Conversation).where(
                Conversation.user_id == user.id,
                Conversation.chat_id == chat_id,
            )
        )
        if conversation is None:
            conversation = Conversation(user_id=user.id, chat_id=chat_id)
            session.add(conversation)
            session.flush()
        return conversation

    def add_message(
        self,
        session: Session,
        *,
        conversation: Conversation,
        role: str,
        content: str,
        model: str | None = None,
    ) -> Message:
        message = Message(conversation_id=conversation.id, role=role, content=content, model=model)
        session.add(message)
        session.flush()
        return message

    def recent_messages(
        self, session: Session, *, conversation: Conversation, limit: int
    ) -> Sequence[Message]:
        statement = (
            select(Message)
            .where(Message.conversation_id == conversation.id)
            .order_by(Message.id.desc())
            .limit(limit)
        )
        return list(reversed(session.scalars(statement).all()))

    def clear_conversation(self, session: Session, *, conversation: Conversation) -> int:
        result = session.execute(delete(Message).where(Message.conversation_id == conversation.id))
        return result.rowcount or 0

    def conversation_message_count(self, session: Session, *, conversation: Conversation) -> int:
        return len(self.recent_messages(session, conversation=conversation, limit=1_000_000))


class ConversationCoachRepository:
    def start_session(
        self,
        session: Session,
        *,
        session_id: str,
        user_id: int,
        conversation_id: int,
        level: str,
        scenario: str,
        correction_style: str,
    ) -> ConversationCoachSession:
        active = self.get_active(session, user_id=user_id)
        if active is not None:
            active.status = "ended"
            active.ended_at = datetime.now(UTC)
        coach_session = ConversationCoachSession(
            id=session_id,
            user_id=user_id,
            conversation_id=conversation_id,
            level=level,
            scenario=scenario,
            correction_style=correction_style,
        )
        session.add(coach_session)
        session.flush()
        return coach_session

    def get_active(self, session: Session, *, user_id: int) -> ConversationCoachSession | None:
        return session.scalar(
            select(ConversationCoachSession)
            .where(
                ConversationCoachSession.user_id == user_id,
                ConversationCoachSession.status == "active",
            )
            .order_by(ConversationCoachSession.started_at.desc())
        )

    def increment_turn(self, session: Session, *, session_id: str) -> None:
        coach_session = session.get(ConversationCoachSession, session_id)
        if coach_session is not None and coach_session.status == "active":
            coach_session.turn_count += 1

    def end_session(
        self,
        session: Session,
        *,
        session_id: str,
        summary: dict[str, object],
    ) -> ConversationCoachSession | None:
        coach_session = session.get(ConversationCoachSession, session_id)
        if coach_session is None:
            return None
        coach_session.status = "ended"
        coach_session.ended_at = datetime.now(UTC)
        coach_session.summary_json = json.dumps(summary, ensure_ascii=False)
        return coach_session

    def recent_messages(
        self,
        session: Session,
        *,
        conversation_id: int,
        started_at: datetime,
        limit: int,
    ) -> Sequence[Message]:
        statement = (
            select(Message)
            .where(
                Message.conversation_id == conversation_id,
                Message.created_at >= started_at,
            )
            .order_by(Message.id.desc())
            .limit(limit)
        )
        return list(reversed(session.scalars(statement).all()))

    def recent_sessions(
        self, session: Session, *, user_id: int, limit: int = 5
    ) -> Sequence[ConversationCoachSession]:
        return session.scalars(
            select(ConversationCoachSession)
            .where(ConversationCoachSession.user_id == user_id)
            .order_by(ConversationCoachSession.started_at.desc())
            .limit(limit)
        ).all()


class WebSearchRepository:
    def set_pending(self, session: Session, *, user_id: int, query: str) -> PendingWebSearch:
        pending = session.scalar(
            select(PendingWebSearch).where(PendingWebSearch.user_id == user_id)
        )
        if pending is None:
            pending = PendingWebSearch(user_id=user_id, query=query)
            session.add(pending)
        else:
            pending.query = query
            pending.created_at = datetime.now(UTC)
        session.flush()
        return pending

    def consume_pending(self, session: Session, *, user_id: int) -> str | None:
        pending = session.scalar(
            select(PendingWebSearch).where(PendingWebSearch.user_id == user_id)
        )
        if pending is None:
            return None
        query = pending.query
        session.delete(pending)
        return query

    def clear_pending(self, session: Session, *, user_id: int) -> None:
        session.execute(delete(PendingWebSearch).where(PendingWebSearch.user_id == user_id))


class KnowledgeRepository:
    def get_by_source_path(self, session: Session, *, source_path: str) -> KnowledgeItem | None:
        return session.scalar(select(KnowledgeItem).where(KnowledgeItem.source_path == source_path))

    def create_or_update(
        self,
        session: Session,
        *,
        source_path: str,
        source_name: str,
        source_type: str,
        content_hash: str,
        chunk_count: int,
    ) -> tuple[KnowledgeItem, bool]:
        item = self.get_by_source_path(session, source_path=source_path)
        if item is None:
            item = KnowledgeItem(
                source_path=source_path,
                source_name=source_name,
                source_type=source_type,
                content_hash=content_hash,
                chunk_count=chunk_count,
            )
            session.add(item)
            session.flush()
            return item, True

        changed = item.content_hash != content_hash
        item.source_name = source_name
        item.source_type = source_type
        item.content_hash = content_hash
        item.chunk_count = chunk_count
        session.flush()
        return item, changed

    def list_items(self, session: Session) -> Sequence[KnowledgeItem]:
        return session.scalars(
            select(KnowledgeItem).order_by(KnowledgeItem.updated_at.desc())
        ).all()

    def get_metadata(self, session: Session, *, knowledge_item_id: int) -> KnowledgeMetadata | None:
        return session.scalar(
            select(KnowledgeMetadata).where(
                KnowledgeMetadata.knowledge_item_id == knowledge_item_id
            )
        )

    def upsert_metadata(
        self,
        session: Session,
        *,
        knowledge_item_id: int,
        tags: dict[str, object],
        source: str,
    ) -> KnowledgeMetadata:
        metadata = self.get_metadata(session, knowledge_item_id=knowledge_item_id)
        if metadata is None:
            metadata = KnowledgeMetadata(knowledge_item_id=knowledge_item_id)
            session.add(metadata)
        metadata.language = str(tags.get("language") or "") or None
        metadata.course = str(tags.get("course") or "") or None
        metadata.level = str(tags.get("level") or "") or None
        metadata.lesson = str(tags.get("lesson") or "") or None
        metadata.content_type = str(tags.get("content_type") or "") or None
        topics = tags.get("topics")
        metadata.topics_json = json.dumps(
            topics if isinstance(topics, list) else [], ensure_ascii=False
        )
        metadata.source = source
        session.flush()
        return metadata


class QuizRepository:
    def create_quiz(
        self,
        session: Session,
        *,
        quiz_id: str,
        user_id: int,
        topic: str,
        source_names: list[str],
        questions: list[dict[str, object]],
    ) -> Quiz:
        quiz = Quiz(
            id=quiz_id,
            user_id=user_id,
            topic=topic,
            source_names_json=json.dumps(source_names, ensure_ascii=False),
            questions_json=json.dumps(questions, ensure_ascii=False),
        )
        session.add(quiz)
        session.flush()
        return quiz

    def create_quality_review(
        self,
        session: Session,
        *,
        quiz_id: str,
        user_id: int,
        score: int,
        status: str,
        issues: list[dict[str, str]],
    ) -> QuizQualityReview:
        review = QuizQualityReview(
            quiz_id=quiz_id,
            user_id=user_id,
            score=score,
            status=status,
            issues_json=json.dumps(issues, ensure_ascii=False),
        )
        session.add(review)
        session.flush()
        return review

    def get_active_quiz(self, session: Session, *, user_id: int) -> Quiz | None:
        return session.scalar(
            select(Quiz)
            .where(Quiz.user_id == user_id, Quiz.status == "active")
            .order_by(Quiz.created_at.desc())
        )

    def complete_quiz(self, session: Session, quiz: Quiz) -> None:
        quiz.status = "completed"
        quiz.completed_at = datetime.now(UTC)

    def record_attempt(
        self,
        session: Session,
        *,
        quiz: Quiz,
        question_index: int,
        question: str,
        user_answer: str,
        correct_answer: str,
        is_correct: bool,
        feedback: str,
    ) -> QuizAttempt:
        attempt = QuizAttempt(
            quiz_id=quiz.id,
            user_id=quiz.user_id,
            question_index=question_index,
            question=question,
            user_answer=user_answer,
            correct_answer=correct_answer,
            is_correct=is_correct,
            feedback=feedback,
        )
        session.add(attempt)
        session.flush()
        return attempt

    def record_wrong_question(
        self,
        session: Session,
        *,
        quiz: Quiz,
        question_index: int,
        question: str,
        user_answer: str,
        correct_answer: str,
        explanation: str,
    ) -> WrongQuestion:
        wrong = WrongQuestion(
            quiz_id=quiz.id,
            user_id=quiz.user_id,
            question_index=question_index,
            topic=quiz.topic,
            question=question,
            user_answer=user_answer,
            correct_answer=correct_answer,
            explanation=explanation,
            source_names_json=quiz.source_names_json,
        )
        session.add(wrong)
        session.flush()
        return wrong

    def list_wrong_questions(
        self, session: Session, *, user_id: int, limit: int = 10
    ) -> Sequence[WrongQuestion]:
        return session.scalars(
            select(WrongQuestion)
            .where(WrongQuestion.user_id == user_id)
            .order_by(WrongQuestion.created_at.desc())
            .limit(limit)
        ).all()

    def update_knowledge_state(
        self, session: Session, *, user_id: int, tag: str, correct: bool
    ) -> None:
        state = session.scalar(
            select(KnowledgeState).where(
                KnowledgeState.user_id == user_id,
                KnowledgeState.knowledge_tag == tag,
            )
        )
        if state is None:
            state = KnowledgeState(user_id=user_id, knowledge_tag=tag)
            session.add(state)
            session.flush()
        if correct:
            state.correct_count += 1
        else:
            state.incorrect_count += 1
        total = state.correct_count + state.incorrect_count
        state.mastery_score = round(state.correct_count / total, 3) if total else 0.0
        state.last_practiced_at = datetime.now(UTC)


    def retryable_wrong_questions(
        self, session: Session, *, user_id: int, limit: int = 3
    ) -> Sequence[tuple[WrongQuestion, WrongQuestionReview | None]]:
        statement = (
            select(WrongQuestion, WrongQuestionReview)
            .outerjoin(
                WrongQuestionReview,
                WrongQuestionReview.wrong_question_id == WrongQuestion.id,
            )
            .where(
                WrongQuestion.user_id == user_id,
                or_(
                    WrongQuestionReview.status.is_(None),
                    WrongQuestionReview.status != "mastered",
                ),
            )
            .order_by(
                WrongQuestionReview.consecutive_correct.asc().nullsfirst(),
                WrongQuestionReview.review_count.asc().nullsfirst(),
                WrongQuestion.created_at.desc(),
            )
            .limit(limit)
        )
        return [(row[0], row[1]) for row in session.execute(statement).all()]

    def record_wrong_question_retry(
        self,
        session: Session,
        *,
        wrong_question_id: int,
        user_id: int,
        correct: bool,
        error_category: str,
    ) -> WrongQuestionReview:
        review = session.scalar(
            select(WrongQuestionReview).where(
                WrongQuestionReview.wrong_question_id == wrong_question_id
            )
        )
        if review is None:
            review = WrongQuestionReview(
                wrong_question_id=wrong_question_id,
                user_id=user_id,
                error_category=error_category,
            )
            session.add(review)
            session.flush()
        review.review_count += 1
        review.last_reviewed_at = datetime.now(UTC)
        if correct:
            review.consecutive_correct += 1
            review.status = "mastered" if review.consecutive_correct >= 2 else "reviewing"
        else:
            review.consecutive_correct = 0
            review.status = "reviewing"
        return review

    def wrong_topic_counts(
        self, session: Session, *, user_id: int, limit: int = 5
    ) -> Sequence[tuple[str, int]]:
        statement = (
            select(WrongQuestion.topic, func.count(WrongQuestion.id))
            .where(WrongQuestion.user_id == user_id)
            .group_by(WrongQuestion.topic)
            .order_by(func.count(WrongQuestion.id).desc(), WrongQuestion.topic.asc())
            .limit(limit)
        )
        return [(str(topic), int(count)) for topic, count in session.execute(statement).all()]

    def weak_points(
        self, session: Session, *, user_id: int, limit: int = 5
    ) -> Sequence[KnowledgeState]:
        return session.scalars(
            select(KnowledgeState)
            .where(KnowledgeState.user_id == user_id)
            .order_by(KnowledgeState.mastery_score.asc(), KnowledgeState.incorrect_count.desc())
            .limit(limit)
        ).all()

    def difficulty_context(
        self, session: Session, *, user_id: int, topic: str
    ) -> tuple[str | None, float | None]:
        profile = session.scalar(select(UserProfile).where(UserProfile.user_id == user_id))
        state = session.scalar(
            select(KnowledgeState).where(
                KnowledgeState.user_id == user_id,
                KnowledgeState.knowledge_tag == topic,
            )
        )
        if state is not None:
            mastery = state.mastery_score
        else:
            mastery = session.scalar(
                select(func.avg(KnowledgeState.mastery_score)).where(
                    KnowledgeState.user_id == user_id
                )
            )
        current_level = profile.current_level if profile is not None else None
        mastery_score = float(mastery) if mastery is not None else None
        return current_level, mastery_score

class KnowledgeInsightRepository:
    SOURCE_LABELS = {
        "quiz": "\u6d4b\u9a8c",
        "wrong_question": "\u9519\u9898\u672c",
        "writing": "\u4f5c\u6587",
        "homework": "\u56fe\u7247\u4f5c\u4e1a",
        "conversation": "\u4f1a\u8bdd",
        "self_report": "\u4e3b\u52a8\u8bf4\u660e",
    }

    def record_observation(
        self,
        session: Session,
        *,
        user_id: int,
        knowledge_tag: str,
        source_type: str,
        error_category: str = "general",
        detail: str = "",
        affects_mastery: bool = True,
    ) -> None:
        tag = knowledge_tag.strip()[:512]
        if not tag:
            return
        observation = session.scalar(
            select(KnowledgeObservation).where(
                KnowledgeObservation.user_id == user_id,
                KnowledgeObservation.knowledge_tag == tag,
                KnowledgeObservation.source_type == source_type,
            )
        )
        now = datetime.now(UTC)
        if observation is None:
            observation = KnowledgeObservation(
                user_id=user_id,
                knowledge_tag=tag,
                source_type=source_type,
                error_category=error_category[:64] or "general",
                detail=detail[:2000],
                last_observed_at=now,
            )
            session.add(observation)
        else:
            observation.observation_count += 1
            observation.error_category = error_category[:64] or observation.error_category
            observation.detail = detail[:2000] or observation.detail
            observation.last_observed_at = now

        if affects_mastery:
            state = session.scalar(
                select(KnowledgeState).where(
                    KnowledgeState.user_id == user_id,
                    KnowledgeState.knowledge_tag == tag,
                )
            )
            if state is None:
                state = KnowledgeState(user_id=user_id, knowledge_tag=tag)
                session.add(state)
                session.flush()
            state.incorrect_count += 1
            total = state.correct_count + state.incorrect_count
            state.mastery_score = round(state.correct_count / total, 3) if total else 0.0
            state.last_practiced_at = now

    def record_error_event(
        self,
        session: Session,
        *,
        user_id: int,
        knowledge_tag: str,
        source_type: str,
        source_id: str | int | None = None,
        error_category: str = "general",
        original_text: str = "",
        corrected_text: str = "",
        explanation: str = "",
        is_resolved: bool = False,
    ) -> KnowledgeErrorEvent | None:
        """Store concrete evidence without replacing the aggregated insight counters."""
        tag = knowledge_tag.strip()[:512]
        if not tag:
            return None
        normalized_source_id = str(source_id)[:128] if source_id is not None else None
        event = None
        if normalized_source_id:
            event = session.scalar(
                select(KnowledgeErrorEvent).where(
                    KnowledgeErrorEvent.user_id == user_id,
                    KnowledgeErrorEvent.source_type == source_type,
                    KnowledgeErrorEvent.source_id == normalized_source_id,
                    KnowledgeErrorEvent.knowledge_tag == tag,
                )
            )
        now = datetime.now(UTC)
        if event is None:
            event = KnowledgeErrorEvent(
                user_id=user_id,
                knowledge_tag=tag,
                source_type=source_type[:32] or "general",
                source_id=normalized_source_id,
                error_category=error_category[:64] or "general",
                original_text=original_text[:4000],
                corrected_text=corrected_text[:4000],
                explanation=explanation[:4000],
                is_resolved=is_resolved,
                resolved_at=now if is_resolved else None,
            )
            session.add(event)
            session.flush()
        else:
            event.error_category = error_category[:64] or event.error_category
            event.original_text = original_text[:4000] or event.original_text
            event.corrected_text = corrected_text[:4000] or event.corrected_text
            event.explanation = explanation[:4000] or event.explanation
            if is_resolved and not event.is_resolved:
                event.is_resolved = True
                event.resolved_at = now
        return event

    def resolve_error_events(
        self,
        session: Session,
        *,
        user_id: int,
        source_type: str,
        source_id: str | int,
        knowledge_tag: str | None = None,
    ) -> int:
        """Mark the concrete error(s) represented by a wrong-question retry as resolved."""
        normalized_source_id = str(source_id)[:128]
        statement = select(KnowledgeErrorEvent).where(
            KnowledgeErrorEvent.user_id == user_id,
            KnowledgeErrorEvent.source_type == source_type,
            KnowledgeErrorEvent.is_resolved.is_(False),
            (KnowledgeErrorEvent.source_id == normalized_source_id)
            | KnowledgeErrorEvent.source_id.like(normalized_source_id + ":%"),
        )
        if knowledge_tag:
            statement = statement.where(KnowledgeErrorEvent.knowledge_tag == knowledge_tag[:512])
        events = session.scalars(statement).all()
        now = datetime.now(UTC)
        for event in events:
            event.is_resolved = True
            event.resolved_at = now
        return len(events)

    def recent_observations(
        self, session: Session, *, user_id: int, limit: int = 10
    ) -> Sequence[KnowledgeObservation]:
        return session.scalars(
            select(KnowledgeObservation)
            .where(KnowledgeObservation.user_id == user_id)
            .order_by(
                KnowledgeObservation.observation_count.desc(),
                KnowledgeObservation.last_observed_at.desc(),
            )
            .limit(limit)
        ).all()

    def recent_error_events(
        self, session: Session, *, user_id: int, limit: int = 20
    ) -> Sequence[KnowledgeErrorEvent]:
        return session.scalars(
            select(KnowledgeErrorEvent)
            .where(KnowledgeErrorEvent.user_id == user_id)
            .order_by(KnowledgeErrorEvent.created_at.desc())
            .limit(limit)
        ).all()

    def error_tracking(
        self, session: Session, *, user_id: int, limit: int = 8
    ) -> list[dict[str, object]]:
        """Aggregate long-term error evidence by knowledge point."""
        events = session.scalars(
            select(KnowledgeErrorEvent)
            .where(KnowledgeErrorEvent.user_id == user_id)
            .order_by(KnowledgeErrorEvent.created_at.desc())
        ).all()
        observations = session.scalars(
            select(KnowledgeObservation)
            .where(KnowledgeObservation.user_id == user_id)
        ).all()
        states = {
            state.knowledge_tag: state
            for state in session.scalars(
                select(KnowledgeState).where(KnowledgeState.user_id == user_id)
            ).all()
        }
        grouped: dict[str, dict[str, object]] = {}
        for event in events:
            item = grouped.setdefault(
                event.knowledge_tag,
                {
                    "knowledge_tag": event.knowledge_tag,
                    "total_count": 0,
                    "unresolved_count": 0,
                    "source_counts": {},
                    "last_error_at": event.created_at,
                    "latest_event": event,
                },
            )
            item["total_count"] = int(item["total_count"]) + 1
            if not event.is_resolved:
                item["unresolved_count"] = int(item["unresolved_count"]) + 1
            source_counts = item["source_counts"]
            assert isinstance(source_counts, dict)
            source_counts[event.source_type] = int(source_counts.get(event.source_type, 0)) + 1

        event_tags = {event.knowledge_tag for event in events}
        for observation in observations:
            item = grouped.setdefault(
                observation.knowledge_tag,
                {
                    "knowledge_tag": observation.knowledge_tag,
                    "total_count": 0,
                    "unresolved_count": 0,
                    "source_counts": {},
                    "last_error_at": observation.last_observed_at,
                    "latest_event": None,
                },
            )
            # Observations predate concrete events. Merge their source counters, but do
            # not re-add unresolved errors when concrete events already track that tag.
            if observation.knowledge_tag not in event_tags:
                item["total_count"] = max(
                    int(item["total_count"]), observation.observation_count
                )
                item["unresolved_count"] = max(
                    int(item["unresolved_count"]), observation.observation_count
                )
            source_counts = item["source_counts"]
            assert isinstance(source_counts, dict)
            source_counts[observation.source_type] = max(
                int(source_counts.get(observation.source_type, 0)),
                observation.observation_count,
            )
            observation_time = observation.last_observed_at.replace(tzinfo=None)
            item_time = item["last_error_at"]
            if hasattr(item_time, "replace"):
                item_time = item_time.replace(tzinfo=None)
            if observation_time > item_time:
                item["last_error_at"] = observation.last_observed_at

        for item in grouped.values():
            state = states.get(str(item["knowledge_tag"]))
            mastery = float(state.mastery_score) if state is not None else 0.0
            item["mastery_score"] = mastery
            unresolved = int(item["unresolved_count"])
            item["status"] = (
                "\u91cd\u70b9\u5f3a\u5316" if unresolved >= 3 or mastery < 0.55
                else "\u7ee7\u7eed\u590d\u4e60" if unresolved > 0 or mastery < 0.8
                else "\u57fa\u672c\u7a33\u5b9a"
            )
        return sorted(
            grouped.values(),
            key=lambda item: (
                -int(item["unresolved_count"]),
                -int(item["total_count"]),
                -float(item["mastery_score"]),
            ),
        )[:limit]


class LearningRepository:
    def get_or_create_profile(self, session: Session, *, user_id: int) -> UserProfile:
        profile = session.scalar(select(UserProfile).where(UserProfile.user_id == user_id))
        if profile is None:
            profile = UserProfile(user_id=user_id)
            session.add(profile)
            session.flush()
        return profile

    def update_profile_field(
        self, session: Session, *, user_id: int, field: str, value: object
    ) -> UserProfile:
        profile = self.get_or_create_profile(session, user_id=user_id)
        setattr(profile, field, value)
        session.flush()
        return profile


    def get_vocabulary(self, session: Session, *, user_id: int, word: str) -> VocabularyItem | None:
        return session.scalar(
            select(VocabularyItem).where(
                VocabularyItem.user_id == user_id,
                VocabularyItem.word == word,
            )
        )

    def set_pending_vocabulary(
        self, session: Session, *, user_id: int, word: str, source_text: str
    ) -> PendingVocabulary:
        pending = session.scalar(
            select(PendingVocabulary).where(PendingVocabulary.user_id == user_id)
        )
        if pending is None:
            pending = PendingVocabulary(user_id=user_id, word=word, source_text=source_text)
            session.add(pending)
        else:
            pending.word = word
            pending.source_text = source_text
            pending.created_at = datetime.now(UTC)
        session.flush()
        return pending

    def consume_pending_vocabulary(self, session: Session, *, user_id: int) -> str | None:
        pending = session.scalar(
            select(PendingVocabulary).where(PendingVocabulary.user_id == user_id)
        )
        if pending is None:
            return None
        word = pending.word
        session.delete(pending)
        return word

    def clear_pending_vocabulary(self, session: Session, *, user_id: int) -> bool:
        pending = session.scalar(
            select(PendingVocabulary).where(PendingVocabulary.user_id == user_id)
        )
        if pending is None:
            return False
        session.delete(pending)
        return True

    def create_or_update_vocabulary(
        self,
        session: Session,
        *,
        user_id: int,
        word: str,
        language: str,
        reading: str | None,
        meaning: str,
        example_sentence: str | None,
        example_translation: str | None,
        source_names: list[str],
    ) -> tuple[VocabularyItem, bool]:
        item = self.get_vocabulary(session, user_id=user_id, word=word)
        if item is None:
            item = VocabularyItem(
                user_id=user_id,
                word=word,
                language=language,
                reading=reading,
                meaning=meaning,
                example_sentence=example_sentence,
                example_translation=example_translation,
                source_names_json=json.dumps(source_names, ensure_ascii=False),
            )
            session.add(item)
            session.flush()
            return item, True
        item.language = language
        item.reading = reading
        item.meaning = meaning
        item.example_sentence = example_sentence
        item.example_translation = example_translation
        item.source_names_json = json.dumps(source_names, ensure_ascii=False)
        session.flush()
        return item, False

    def list_vocabulary(
        self, session: Session, *, user_id: int, limit: int = 20
    ) -> Sequence[VocabularyItem]:
        return session.scalars(
            select(VocabularyItem)
            .where(VocabularyItem.user_id == user_id)
            .order_by(VocabularyItem.updated_at.desc())
            .limit(limit)
        ).all()

    def due_vocabulary(
        self, session: Session, *, user_id: int, now: datetime, limit: int
    ) -> Sequence[VocabularyItem]:
        return session.scalars(
            select(VocabularyItem)
            .where(
                VocabularyItem.user_id == user_id,
                VocabularyItem.due_at <= now,
            )
            .order_by(VocabularyItem.due_at.asc())
            .limit(limit)
        ).all()

    def create_review_session(
        self, session: Session, *, session_id: str, user_id: int, vocabulary_ids: list[int]
    ) -> ReviewSession:
        review_session = ReviewSession(
            id=session_id,
            user_id=user_id,
            vocabulary_ids_json=json.dumps(vocabulary_ids),
        )
        session.add(review_session)
        session.flush()
        return review_session

    def get_active_review_session(self, session: Session, *, user_id: int) -> ReviewSession | None:
        return session.scalar(
            select(ReviewSession)
            .where(ReviewSession.user_id == user_id, ReviewSession.status == "active")
            .order_by(ReviewSession.created_at.desc())
        )

    def vocabulary_by_ids(
        self, session: Session, vocabulary_ids: list[int]
    ) -> list[VocabularyItem]:
        rows = session.scalars(
            select(VocabularyItem).where(VocabularyItem.id.in_(vocabulary_ids))
        ).all()
        by_id = {item.id: item for item in rows}
        return [by_id[item_id] for item_id in vocabulary_ids if item_id in by_id]

    def record_vocabulary_review(
        self,
        session: Session,
        *,
        review_session: ReviewSession,
        item: VocabularyItem,
        outcome: str,
        now: datetime,
    ) -> VocabularyReview:
        if outcome == "known":
            item.repetitions += 1
            item.interval_days = (
                1 if item.interval_days <= 0 else min(item.interval_days * 2 + 1, 60)
            )
        else:
            item.repetitions = 0
            item.interval_days = 1
        item.last_reviewed_at = now
        item.due_at = now + timedelta(days=item.interval_days)
        review = VocabularyReview(
            review_session_id=review_session.id,
            vocabulary_id=item.id,
            user_id=review_session.user_id,
            outcome=outcome,
            interval_days=item.interval_days,
            next_due_at=item.due_at,
        )
        session.add(review)
        session.flush()
        return review

    def complete_review_session(self, session: Session, review_session: ReviewSession) -> None:
        review_session.status = "completed"
        review_session.completed_at = datetime.now(UTC)

    def add_learning_record(
        self, session: Session, *, user_id: int, record_type: str, details: dict[str, object]
    ) -> LearningRecord:
        record = LearningRecord(
            user_id=user_id,
            record_type=record_type,
            details_json=json.dumps(details, ensure_ascii=False),
        )
        session.add(record)
        session.flush()
        return record

    def daily_stats(self, session: Session, *, user_id: int, day: str) -> dict[str, object]:
        message_count = (
            session.scalar(
                select(func.count(Message.id))
                .join(Conversation, Message.conversation_id == Conversation.id)
                .where(Conversation.user_id == user_id, func.date(Message.created_at) == day)
            )
            or 0
        )
        quiz_attempt_count = (
            session.scalar(
                select(func.count(QuizAttempt.id)).where(
                    QuizAttempt.user_id == user_id,
                    func.date(QuizAttempt.created_at) == day,
                )
            )
            or 0
        )
        quiz_correct_count = (
            session.scalar(
                select(func.count(QuizAttempt.id)).where(
                    QuizAttempt.user_id == user_id,
                    QuizAttempt.is_correct.is_(True),
                    func.date(QuizAttempt.created_at) == day,
                )
            )
            or 0
        )
        review_count = (
            session.scalar(
                select(func.count(VocabularyReview.id)).where(
                    VocabularyReview.user_id == user_id,
                    func.date(VocabularyReview.reviewed_at) == day,
                )
            )
            or 0
        )
        new_words = (
            session.scalar(
                select(func.count(VocabularyItem.id)).where(
                    VocabularyItem.user_id == user_id,
                    func.date(VocabularyItem.created_at) == day,
                )
            )
            or 0
        )
        weak_points = session.scalars(
            select(KnowledgeState)
            .where(KnowledgeState.user_id == user_id)
            .order_by(KnowledgeState.mastery_score.asc(), KnowledgeState.incorrect_count.desc())
            .limit(3)
        ).all()
        return {
            "messages": message_count,
            "quiz_attempts": quiz_attempt_count,
            "quiz_correct": quiz_correct_count,
            "reviews": review_count,
            "new_words": new_words,
            "weak_points": weak_points,
        }


class HomeworkRepository:
    def create_submission(
        self,
        session: Session,
        *,
        submission_id: str,
        user_id: int,
        message_id: str,
        detected_language: str,
        homework_type: str,
        ocr_text: str,
        analysis: dict[str, object],
        source_names: list[str],
    ) -> HomeworkSubmission:
        submission = HomeworkSubmission(
            id=submission_id,
            user_id=user_id,
            message_id=message_id,
            detected_language=detected_language,
            homework_type=homework_type,
            ocr_text=ocr_text,
            analysis_json=json.dumps(analysis, ensure_ascii=False),
            source_names_json=json.dumps(source_names, ensure_ascii=False),
        )
        session.add(submission)
        session.flush()
        return submission

    def recent_submissions(
        self, session: Session, *, user_id: int, limit: int = 5
    ) -> Sequence[HomeworkSubmission]:
        return session.scalars(
            select(HomeworkSubmission)
            .where(HomeworkSubmission.user_id == user_id)
            .order_by(HomeworkSubmission.created_at.desc())
            .limit(limit)
        ).all()


class WritingRepository:
    def create_submission(
        self,
        session: Session,
        *,
        submission_id: str,
        user_id: int,
        original_text: str,
        overall_score: int,
        grammar_score: int,
        vocabulary_score: int,
        naturalness_score: int,
        corrected_text: str,
        natural_version: str,
        feedback: dict[str, object],
        source_names: list[str],
    ) -> WritingSubmission:
        submission = WritingSubmission(
            id=submission_id,
            user_id=user_id,
            original_text=original_text,
            overall_score=overall_score,
            grammar_score=grammar_score,
            vocabulary_score=vocabulary_score,
            naturalness_score=naturalness_score,
            corrected_text=corrected_text,
            natural_version=natural_version,
            feedback_json=json.dumps(feedback, ensure_ascii=False),
            source_names_json=json.dumps(source_names, ensure_ascii=False),
        )
        session.add(submission)
        session.flush()
        return submission

    def recent_submissions(
        self, session: Session, *, user_id: int, limit: int = 5
    ) -> Sequence[WritingSubmission]:
        return session.scalars(
            select(WritingSubmission)
            .where(WritingSubmission.user_id == user_id)
            .order_by(WritingSubmission.created_at.desc())
            .limit(limit)
        ).all()


class ReminderRepository:
    def get_or_create(self, session: Session, *, user_id: int) -> ReminderSetting:
        setting = session.scalar(
            select(ReminderSetting).where(ReminderSetting.user_id == user_id)
        )
        if setting is None:
            setting = ReminderSetting(user_id=user_id)
            session.add(setting)
            session.flush()
        return setting

    def list_enabled(self, session: Session) -> Sequence[tuple[ReminderSetting, str]]:
        return session.scalars(
            select(ReminderSetting)
            .where(
                ReminderSetting.enabled.is_(True), ReminderSetting.reminder_time.is_not(None)
            )
            .order_by(ReminderSetting.id.asc())
        ).all()

    def mark_sent(self, session: Session, *, setting_id: int, sent_date: date) -> None:
        setting = session.get(ReminderSetting, setting_id)
        if setting is not None:
            setting.last_sent_date = sent_date


class PlannerRepository:
    def archive_active_plans(self, session: Session, *, user_id: int) -> None:
        plans = session.scalars(
            select(LearningPlan).where(
                LearningPlan.user_id == user_id, LearningPlan.status == "active"
            )
        ).all()
        for plan in plans:
            plan.status = "archived"

    def create_plan(
        self,
        session: Session,
        *,
        plan_id: str,
        user_id: int,
        goal: str,
        duration_weeks: int,
        overview: str,
        weeks_json: str,
        source_names_json: str,
        start_date: date,
        end_date: date,
    ) -> LearningPlan:
        self.archive_active_plans(session, user_id=user_id)
        plan = LearningPlan(
            id=plan_id,
            user_id=user_id,
            goal=goal,
            duration_weeks=duration_weeks,
            overview=overview,
            weeks_json=weeks_json,
            source_names_json=source_names_json,
            start_date=start_date,
            end_date=end_date,
        )
        session.add(plan)
        session.flush()
        return plan

    def get_active_plan(self, session: Session, *, user_id: int) -> LearningPlan | None:
        return session.scalar(
            select(LearningPlan)
            .where(LearningPlan.user_id == user_id, LearningPlan.status == "active")
            .order_by(LearningPlan.created_at.desc())
        )

    def tasks_for_day(
        self, session: Session, *, user_id: int, due_date: date
    ) -> Sequence[StudyTask]:
        return session.scalars(
            select(StudyTask)
            .where(StudyTask.user_id == user_id, StudyTask.due_date == due_date)
            .order_by(StudyTask.priority.asc(), StudyTask.id.asc())
        ).all()

    def create_task(
        self,
        session: Session,
        *,
        plan_id: str,
        user_id: int,
        due_date: date,
        title: str,
        description: str,
        category: str,
        estimated_minutes: int,
        priority: int,
        details: dict[str, object],
    ) -> StudyTask:
        task = StudyTask(
            plan_id=plan_id,
            user_id=user_id,
            due_date=due_date,
            title=title,
            description=description,
            category=category,
            estimated_minutes=estimated_minutes,
            priority=priority,
            details_json=json.dumps(details, ensure_ascii=False),
        )
        session.add(task)
        session.flush()
        return task

    def mark_task_complete(
        self, session: Session, *, user_id: int, task_id: int
    ) -> StudyTask | None:
        task = session.scalar(
            select(StudyTask).where(StudyTask.id == task_id, StudyTask.user_id == user_id)
        )
        if task is not None and task.status != "completed":
            task.status = "completed"
            task.completed_at = datetime.now(UTC)
        return task

    def task_totals(self, session: Session, *, user_id: int, plan_id: str) -> tuple[int, int]:
        total = (
            session.scalar(
                select(func.count(StudyTask.id)).where(
                    StudyTask.user_id == user_id,
                    StudyTask.plan_id == plan_id,
                )
            )
            or 0
        )
        completed = (
            session.scalar(
                select(func.count(StudyTask.id)).where(
                    StudyTask.user_id == user_id,
                    StudyTask.plan_id == plan_id,
                    StudyTask.status == "completed",
                )
            )
            or 0
        )
        return total, completed

    def wrong_question_count(self, session: Session, *, user_id: int) -> int:
        return (
            session.scalar(
                select(func.count(WrongQuestion.id)).where(WrongQuestion.user_id == user_id)
            )
            or 0
        )

    def weak_points(
        self, session: Session, *, user_id: int, limit: int = 2
    ) -> Sequence[KnowledgeState]:
        return session.scalars(
            select(KnowledgeState)
            .where(KnowledgeState.user_id == user_id)
            .order_by(KnowledgeState.mastery_score.asc(), KnowledgeState.incorrect_count.desc())
            .limit(limit)
        ).all()
