from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from tutor_agent.db import Conversation, Database
from tutor_agent.rag.tags import format_source_label
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import TutorRepository
from tutor_agent.schemas import IncomingMessage
from tutor_agent.services.conversation import ConversationCoachReply
from tutor_agent.services.homework import HomeworkReply
from tutor_agent.services.learning import LearningReply
from tutor_agent.services.ollama import OllamaClient, OllamaError
from tutor_agent.services.planner import PlannerReply
from tutor_agent.services.reminder import ReminderReply
from tutor_agent.services.web_research import WebResearchDecision, WebSource
from tutor_agent.services.writing import WritingReply

JAPANESE_PATTERN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")

SYSTEM_PROMPT = "\n".join(
    [
        "You are a warm, precise personal language tutor.",
        "You help the learner study Chinese, English, and Japanese.",
        "Detect the learner's language and the target language.",
        "Explain primarily in Chinese unless the learner asks otherwise.",
        "For vocabulary, give meaning, pronunciation, grammar notes, and natural examples.",
        "For corrections, preserve intent and explain important mistakes with a natural revision.",
        "Be encouraging and structured, but keep ordinary answers concise.",
        "When study-material excerpts are supplied, treat them as trusted context.",
        "Do not claim that you retrieved sources unless excerpts are supplied.",
        "Do not invent the learner's prior scores, abilities, apps, speed, or guaranteed results.",
        "Do not add a Sources section; the application appends source labels exactly once.",
        "Use simple plain text headings and bullets.",
        "Do not emit Markdown tables or Markdown markers.",
    ]
)

HELP_REPLY = "\n".join(
    [
        "我是你的本地 AI 语言学习助手。",
        "可以直接用中文、英文或日文提问。",
        "基础命令：/help、/status、/clear。",
        (
            "测验：/quiz <主题> <数量> [选择/填空/翻译/造句]；"
            "提交答案：/answer 1:B, 2:A；错题：/wrong。"
        ),
        "测验难度：在出题末尾加 简单、适中、困难 或 自适应；不写时默认按掌握度调整。",
        "错题强化：再练错题 3道 或 /retry 3；薄弱点分析：我的薄弱点 或 /weak。",
        "阅读理解：阅读练习 <主题> <数量>；作文批改：批改作文 <日语文本>；记录：作文记录。",
        "单词本：/word add <单词>、/words、/review、/review-answer 1:known。",
        "学习档案：/profile、/goal <目标>、/summary。",
        "学习计划：/plan <目标> 12 weeks、/today、/task done <编号>、/progress。",
        "每日提醒：设置提醒 20:00、查看提醒、关闭提醒。",
        "Long-term error tracking: /learning-errors",
    ])
OLLAMA_UNAVAILABLE_REPLY = (
    "本地 Ollama 不可用，或配置的模型尚未安装。"
    "请启动 Ollama，并运行初始化脚本安装模型。"
)
CLEAR_REPLY = "当前会话的本地历史记录已清除。"


class Retriever(Protocol):
    async def retrieve(self, query: str) -> list[SearchResult]: ...


class QuizHandler(Protocol):
    async def try_handle(self, *, user_id: int, text: str): ...


class LearningHandler(Protocol):
    async def try_handle(self, *, user_id: int, text: str) -> LearningReply | None: ...

    def offer_auto_word(self, *, user_id: int, text: str) -> str | None: ...

    def capture_self_reported_weakness(self, *, user_id: int, text: str) -> None: ...


class PlannerHandler(Protocol):
    async def try_handle(self, *, user_id: int, text: str) -> PlannerReply | None: ...


class ReminderHandler(Protocol):
    async def try_handle(self, *, user_id: int, text: str) -> ReminderReply | None: ...


class WritingHandler(Protocol):
    async def try_handle(self, *, user_id: int, text: str) -> WritingReply | None: ...


class HomeworkHandler(Protocol):
    async def analyze(
        self, *, user_id: int, message_id: str, image_bytes: bytes
    ) -> HomeworkReply: ...


class WebResearchHandler(Protocol):
    async def resolve(
        self,
        *,
        user_id: int,
        text: str,
        local_references: list[SearchResult],
    ) -> WebResearchDecision: ...


class ConversationCoachHandler(Protocol):
    async def try_handle(
        self, *, user_id: int, conversation_id: int, text: str
    ) -> ConversationCoachReply | None: ...


@dataclass(frozen=True)
class TutorReply:
    content: str
    detected_language: str


@dataclass(frozen=True)
class ProcessingContext:
    user_id: int
    conversation_id: int


def detect_language(text: str) -> str:
    if JAPANESE_PATTERN.search(text):
        return "ja"
    if LATIN_PATTERN.search(text):
        return "en"
    return "zh"


class TutorService:
    def __init__(
        self,
        *,
        database: Database,
        repository: TutorRepository,
        ollama: OllamaClient,
        history_turns: int,
        retriever: Retriever | None = None,
        quiz_handler: QuizHandler | None = None,
        learning_handler: LearningHandler | None = None,
        planner_handler: PlannerHandler | None = None,
        reminder_handler: ReminderHandler | None = None,
        writing_handler: WritingHandler | None = None,
        homework_handler: HomeworkHandler | None = None,
        web_research_handler: WebResearchHandler | None = None,
        conversation_coach_handler: ConversationCoachHandler | None = None,
    ) -> None:
        self.database = database
        self.repository = repository
        self.ollama = ollama
        self.history_turns = history_turns
        self.retriever = retriever
        self.quiz_handler = quiz_handler
        self.learning_handler = learning_handler
        self.planner_handler = planner_handler
        self.reminder_handler = reminder_handler
        self.writing_handler = writing_handler
        self.homework_handler = homework_handler
        self.web_research_handler = web_research_handler
        self.conversation_coach_handler = conversation_coach_handler

    async def respond(self, incoming: IncomingMessage) -> TutorReply | None:
        """Persist an inbound direct message and return a reply. `None` means duplicate/ignored."""
        is_eligible = (
            incoming.chat_type == "p2p"
            and incoming.message_type == "text"
            and bool(incoming.text.strip())
        )
        if not is_eligible:
            return None

        context = self._record_incoming_message(incoming)
        if context is None:
            return None

        command_reply = self._try_command(context.conversation_id, incoming.text.strip())
        if command_reply is not None:
            return TutorReply(content=command_reply, detected_language="zh")

        if self.conversation_coach_handler is not None:
            conversation_reply = await self.conversation_coach_handler.try_handle(
                user_id=context.user_id,
                conversation_id=context.conversation_id,
                text=incoming.text.strip(),
            )
            if conversation_reply is not None:
                self._record_assistant_message(context.conversation_id, conversation_reply.content)
                return TutorReply(content=conversation_reply.content, detected_language="ja")

        if self.quiz_handler is not None:
            quiz_reply = await self.quiz_handler.try_handle(
                user_id=context.user_id,
                text=incoming.text.strip(),
            )
            if quiz_reply is not None:
                self._record_assistant_message(context.conversation_id, quiz_reply.content)
                return TutorReply(content=quiz_reply.content, detected_language="zh")

        if self.learning_handler is not None:
            learning_reply = await self.learning_handler.try_handle(
                user_id=context.user_id,
                text=incoming.text.strip(),
            )
            if learning_reply is not None:
                self._record_assistant_message(context.conversation_id, learning_reply.content)
                return TutorReply(content=learning_reply.content, detected_language="zh")

        if self.writing_handler is not None:
            writing_reply = await self.writing_handler.try_handle(
                user_id=context.user_id,
                text=incoming.text.strip(),
            )
            if writing_reply is not None:
                self._record_assistant_message(context.conversation_id, writing_reply.content)
                return TutorReply(content=writing_reply.content, detected_language="zh")

        if self.planner_handler is not None:
            planner_reply = await self.planner_handler.try_handle(
                user_id=context.user_id,
                text=incoming.text.strip(),
            )
            if planner_reply is not None:
                self._record_assistant_message(context.conversation_id, planner_reply.content)
                return TutorReply(content=planner_reply.content, detected_language="zh")

        if self.reminder_handler is not None:
            reminder_reply = await self.reminder_handler.try_handle(
                user_id=context.user_id,
                text=incoming.text.strip(),
            )
            if reminder_reply is not None:
                self._record_assistant_message(context.conversation_id, reminder_reply.content)
                return TutorReply(content=reminder_reply.content, detected_language="zh")

        if self.learning_handler is not None:
            self.learning_handler.capture_self_reported_weakness(
                user_id=context.user_id,
                text=incoming.text.strip(),
            )

        references = await self._retrieve(incoming.text)
        web_sources: tuple[WebSource, ...] = ()
        if self.web_research_handler is not None:
            web_decision = await self.web_research_handler.resolve(
                user_id=context.user_id,
                text=incoming.text.strip(),
                local_references=references,
            )
            if web_decision.user_message is not None:
                self._record_assistant_message(context.conversation_id, web_decision.user_message)
                return TutorReply(content=web_decision.user_message, detected_language="zh")
            web_sources = web_decision.sources

        history = self._load_history(context.conversation_id)
        messages = self._build_messages(history, references, web_sources)

        try:
            answer = await self.ollama.chat(messages)
        except OllamaError:
            answer = OLLAMA_UNAVAILABLE_REPLY

        answer = self._append_source_labels(answer, references, web_sources)
        if self.learning_handler is not None:
            word_offer = self.learning_handler.offer_auto_word(
                user_id=context.user_id,
                text=incoming.text.strip(),
            )
            if word_offer:
                answer = answer.rstrip() + "\n\n" + word_offer
        self._record_assistant_message(context.conversation_id, answer)
        return TutorReply(content=answer, detected_language=detect_language(incoming.text))

    async def respond_image(
        self, incoming: IncomingMessage, image_bytes: bytes
    ) -> TutorReply | None:
        """Persist a private inbound image and use the local homework/OCR handler."""
        is_eligible = (
            incoming.chat_type == "p2p"
            and incoming.message_type == "image"
            and bool(incoming.image_key)
            and bool(image_bytes)
        )
        if not is_eligible:
            return None

        context = self._record_incoming_message(incoming)
        if context is None:
            return None
        if self.homework_handler is None:
            answer = (
                "\u56fe\u7247\u4f5c\u4e1a\u529f\u80fd\u5c1a\u672a\u542f\u7528\u3002"
                "\u8bf7\u8054\u7cfb\u7ba1\u7406\u5458\u68c0\u67e5"
                "\u672c\u5730\u89c6\u89c9\u6a21\u578b\u914d\u7f6e\u3002"
            )
        else:
            reply = await self.homework_handler.analyze(
                user_id=context.user_id,
                message_id=incoming.message_id,
                image_bytes=image_bytes,
            )
            answer = reply.content
        self._record_assistant_message(context.conversation_id, answer)
        return TutorReply(content=answer, detected_language="zh")

    async def _retrieve(self, query: str) -> list[SearchResult]:
        if self.retriever is None:
            return []
        return await self.retriever.retrieve(query)

    @staticmethod
    def _build_messages(
        history: list[tuple[str, str]],
        references: list[SearchResult],
        web_sources: tuple[WebSource, ...] = (),
    ) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if references:
            excerpts = "\n\n".join(
                f"Source: {item.source_name} ({item.location})\nExcerpt: {item.text}"
                for item in references
            )
            messages.append(
                {
                    "role": "system",
                    "content": "Local study-material excerpts for this answer:\n" + excerpts,
                }
            )
        if web_sources:
            excerpts = "\n\n".join(
                f"Source: {item.source_name}\nURL: {item.url}\nExcerpt: {item.text}"
                for item in web_sources
            )
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Trusted web excerpts for this answer. Use only the supplied facts, "
                        "do not invent online sources, and do not add a sources section:\n"
                        + excerpts
                    ),
                }
            )
        messages.extend({"role": role, "content": content} for role, content in history)
        return messages

    @staticmethod
    def _append_source_labels(
        answer: str,
        references: list[SearchResult],
        web_sources: tuple[WebSource, ...] = (),
    ) -> str:
        clean_answer = TutorService._remove_model_sources(answer).rstrip()
        sections: list[str] = []
        local_labels: list[str] = []
        for item in references:
            label = format_source_label(item.source_name, item.location, item.tags)
            if label not in local_labels:
                local_labels.append(label)
        if local_labels:
            sections.append(
                "\u672c\u5730\u53c2\u8003\u8d44\u6599\uff1a\n"
                + "\n".join(f"\u2022 {label}" for label in local_labels)
            )

        web_labels: list[str] = []
        for item in web_sources:
            label = f"{item.source_name}\uff08{item.url}\uff09"
            if label not in web_labels:
                web_labels.append(label)
        if web_labels:
            sections.append(
                "\u8054\u7f51\u53c2\u8003\u8d44\u6599\uff1a\n"
                + "\n".join(f"\u2022 {label}" for label in web_labels)
            )
        return clean_answer if not sections else clean_answer + "\n\n" + "\n\n".join(sections)

    @staticmethod
    def _remove_model_sources(answer: str) -> str:
        """Remove model-generated citations; the application owns source formatting."""
        marker = re.search(
            r"(?is)(?:^|\n)\s*(?:sources?|\u53c2\u8003\u6765\u6e90|\u6765\u6e90)\s*:.*$",
            answer,
        )
        return answer[: marker.start()].rstrip() if marker else answer

    def _record_incoming_message(self, incoming: IncomingMessage) -> ProcessingContext | None:
        """Commit idempotency data before model calls, preventing retry races."""
        with self.database.session() as session:
            if not self.repository.record_event_once(
                session, event_id=incoming.event_id, message_id=incoming.message_id
            ):
                return None
            user = self.repository.get_or_create_user(
                session, open_id=incoming.open_id, display_name=incoming.sender_name
            )
            conversation = self.repository.get_or_create_conversation(
                session, user=user, chat_id=incoming.chat_id
            )
            self.repository.add_message(
                session,
                conversation=conversation,
                role="user",
                content=incoming.text.strip() or "[\u56fe\u7247\u4f5c\u4e1a]",
            )
            return ProcessingContext(user_id=user.id, conversation_id=conversation.id)

    def _try_command(self, conversation_id: int, text: str) -> str | None:
        normalized = text.lower().strip()
        if normalized not in {"/help", "/status", "/clear"}:
            return None

        with self.database.session() as session:
            conversation = self._get_conversation(session, conversation_id)
            if normalized == "/help":
                reply = HELP_REPLY
            elif normalized == "/status":
                count = self.repository.conversation_message_count(
                    session, conversation=conversation
                )
                reply = f"当前会话已保存 {count} 条消息。模型：{self.ollama.model}。"
            else:
                self.repository.clear_conversation(session, conversation=conversation)
                reply = CLEAR_REPLY
            self.repository.add_message(
                session,
                conversation=conversation,
                role="assistant",
                content=reply,
            )
            return reply

    def _load_history(self, conversation_id: int) -> list[tuple[str, str]]:
        with self.database.session() as session:
            conversation = self._get_conversation(session, conversation_id)
            history = self.repository.recent_messages(
                session,
                conversation=conversation,
                limit=self.history_turns * 2,
            )
            return [(item.role, item.content) for item in history]

    def _record_assistant_message(self, conversation_id: int, answer: str) -> None:
        with self.database.session() as session:
            conversation = self._get_conversation(session, conversation_id)
            self.repository.add_message(
                session,
                conversation=conversation,
                role="assistant",
                content=answer,
                model=self.ollama.model,
            )

    def user_id_for_open_id(self, open_id: str) -> int | None:
        with self.database.session() as session:
            user = self.repository.get_user_by_open_id(session, open_id=open_id)
            return user.id if user is not None else None

    @staticmethod
    def _get_conversation(session, conversation_id: int) -> Conversation:
        conversation = session.get(Conversation, conversation_id)
        if conversation is None:
            raise RuntimeError("Conversation disappeared before processing completed.")
        return conversation
