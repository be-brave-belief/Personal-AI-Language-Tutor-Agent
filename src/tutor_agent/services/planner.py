from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from tutor_agent.config import Settings
from tutor_agent.db import Database
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import LearningRepository, PlannerRepository
from tutor_agent.services.ollama import OllamaClient, OllamaError

PLAN_PREFIXES = (
    "/plan",
    "\u751f\u6210\u5b66\u4e60\u8ba1\u5212",
    "\u5236\u5b9a\u5b66\u4e60\u8ba1\u5212",
)
TODAY_COMMANDS = ("/today", "\u4eca\u65e5\u4efb\u52a1")
COMPLETE_PREFIXES = ("/task done", "\u5b8c\u6210\u4efb\u52a1")
PROGRESS_COMMANDS = ("/progress", "\u5b66\u4e60\u8fdb\u5ea6")
WEEK_PATTERN = re.compile(r"(\d{1,2})\s*(?:weeks?|\u5468)", re.IGNORECASE)
DAY_PATTERN = re.compile(r"(\d{1,3})\s*(?:days?|\u5929)", re.IGNORECASE)
PLAN_INTENT_PATTERN = re.compile(
    r"(?:\u5236\u5b9a|\u751f\u6210|\u5b89\u6392|\u89c4\u5212).{0,12}(?:\u5b66\u4e60|\u5b66\u5b8c|\u590d\u4e60|\u7ec3\u4e60|\u5907\u8003|\u8ba1\u5212)"
)
TASK_ID_PATTERN = re.compile(r"\d+")
TARGET_DAYS_PATTERN = re.compile(r"\uff08\u76ee\u6807\u5468\u671f\uff1a(\d+)\u5929\uff09$")


class Searcher(Protocol):
    async def retrieve(self, query: str) -> list[SearchResult]: ...


class PlanWeek(BaseModel):
    week_number: int = Field(ge=1, le=16)
    focus: str = Field(min_length=1)
    milestone: str = Field(min_length=1)


class PlanEnvelope(BaseModel):
    overview: str = Field(min_length=1)
    weeks: list[PlanWeek] = Field(min_length=1, max_length=16)


@dataclass(frozen=True)
class PlannerReply:
    content: str


@dataclass(frozen=True)
class TodayTaskSnapshot:
    content: str
    goal: str | None
    tasks: list[dict[str, object]]


class PlannerService:
    def __init__(
        self,
        *,
        settings: Settings,
        database: Database,
        planner_repository: PlannerRepository,
        learning_repository: LearningRepository,
        ollama: OllamaClient,
        retriever: Searcher | None,
    ) -> None:
        self.settings = settings
        self.database = database
        self.planner_repository = planner_repository
        self.learning_repository = learning_repository
        self.ollama = ollama
        self.retriever = retriever

    async def try_handle(self, *, user_id: int, text: str) -> PlannerReply | None:
        normalized = text.strip()
        if self._starts_with(normalized, PLAN_PREFIXES) or self._is_natural_plan_request(
            normalized
        ):
            return await self._create_plan(user_id=user_id, text=normalized)
        if self._equals(normalized, TODAY_COMMANDS):
            return self._today_tasks(user_id=user_id)
        if self._starts_with(normalized, COMPLETE_PREFIXES):
            return self._complete_task(user_id=user_id, text=normalized)
        if self._equals(normalized, PROGRESS_COMMANDS):
            return self._progress(user_id=user_id)
        return None

    @staticmethod
    def _equals(text: str, commands: tuple[str, ...]) -> bool:
        return text.lower() in {command.lower() for command in commands}

    @classmethod
    def is_today_request(cls, text: str) -> bool:
        return cls._equals(text.strip(), TODAY_COMMANDS)

    @staticmethod
    def _starts_with(text: str, prefixes: tuple[str, ...]) -> bool:
        lowered = text.lower()
        return any(lowered.startswith(prefix.lower()) for prefix in prefixes)

    async def _create_plan(self, *, user_id: int, text: str) -> PlannerReply:
        requested_goal, duration_weeks = self._parse_plan_request(text)
        with self.database.session() as session:
            profile = self.learning_repository.get_or_create_profile(session, user_id=user_id)
        goal = requested_goal or profile.goal
        if not goal:
            return PlannerReply(
                content=(
                    "请先设置学习目标，例如：/goal 通过 JLPT N2，"
                    "然后发送 /plan 12 weeks 创建计划。"
                )
            )

        references = (
            await self.retriever.retrieve(goal)
            if self.retriever is not None and self._should_use_rag(text)
            else []
        )
        excerpts = "\n\n".join(
            f"Source: {item.source_name} ({item.location})\nExcerpt: {item.text}"
            for item in references
        )
        target_days = self._target_days(goal)
        duration_text = f"{target_days} days" if target_days else f"{duration_weeks} weeks"
        prompt = [
            {
                "role": "system",
                "content": (
                    "Return JSON only. Create a realistic weekly personal language-study plan. "
                    "Each week needs a focused theme and an observable milestone. "
                    "Use Chinese for the overview, focus, and milestone. Keep every field concise. "
                    "Do not invent prior quiz scores, memory claims, apps, "
                    "speed promises, or guaranteed results. "
                    "If the target duration is under seven days, create one short-term phase "
                    "instead of describing it as a one-week plan. "
                    "Do not add a Sources section; the application will add sources."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Goal: {goal}\nTarget duration: {duration_text}\n"
                    f"Stored phase count: {duration_weeks}\n"
                    f"Daily available minutes: {profile.daily_minutes or 30}\n"
                    f"Current level: {profile.current_level or 'Not set'}\n"
                    f"Languages: {profile.languages}\n"
                    f"Study material excerpts:\n{excerpts or 'No matching local excerpts found.'}\n"
                    "Return exactly the requested number of weekly entries."
                ),
            },
        ]
        try:
            payload = await self.ollama.chat_json(prompt, PlanEnvelope.model_json_schema())
            generated = PlanEnvelope.model_validate(payload)
        except (OllamaError, ValidationError):
            return PlannerReply(
                content="暂时无法生成结构化学习计划，请稍后重新发送 /plan。"
            )

        if len(generated.weeks) < duration_weeks:
            return PlannerReply(
                content=(
                    "模型返回的计划周数不足，请重新发送学习计划命令。"
                )
            )
        weeks = [week.model_dump() for week in generated.weeks[:duration_weeks]]
        today = date.today()
        end_date = today + timedelta(days=duration_weeks * 7 - 1)
        source_names = self._source_names(references)
        with self.database.session() as session:
            self.planner_repository.create_plan(
                session,
                plan_id=str(uuid.uuid4()),
                user_id=user_id,
                goal=goal,
                duration_weeks=duration_weeks,
                overview=generated.overview,
                weeks_json=json.dumps(weeks, ensure_ascii=False),
                source_names_json=json.dumps(source_names, ensure_ascii=False),
                start_date=today,
                end_date=end_date,
            )
            self.learning_repository.add_learning_record(
                session,
                user_id=user_id,
                record_type="learning_plan_created",
                details={"goal": goal, "duration_weeks": duration_weeks},
            )
        return PlannerReply(
            content=self._format_plan(
                goal=goal,
                overview=generated.overview,
                weeks=weeks,
                source_names=source_names,
            )
        )

    def _today_tasks(self, *, user_id: int) -> PlannerReply:
        today = date.today()
        now = self._utc_now()
        with self.database.session() as session:
            plan = self.planner_repository.get_active_plan(session, user_id=user_id)
            if plan is None:
                return PlannerReply(
                    content="当前没有进行中的学习计划，请先发送 /plan <目标> 12 weeks。"
                )
            tasks = list(
                self.planner_repository.tasks_for_day(session, user_id=user_id, due_date=today)
            )
            if not tasks:
                profile = self.learning_repository.get_or_create_profile(session, user_id=user_id)
                due_words = self.learning_repository.due_vocabulary(
                    session,
                    user_id=user_id,
                    now=now,
                    limit=self.settings.review_batch_size,
                )
                wrong_count = self.planner_repository.wrong_question_count(session, user_id=user_id)
                weak_points = self.planner_repository.weak_points(session, user_id=user_id)
                weeks = json.loads(plan.weeks_json)
                elapsed_days = max((today - plan.start_date).days, 0)
                week_index = min(elapsed_days // 7, len(weeks) - 1)
                week = weeks[week_index]
                daily_minutes = profile.daily_minutes or 30
                tasks = self._create_today_tasks(
                    session=session,
                    plan=plan,
                    user_id=user_id,
                    today=today,
                    week=week,
                    daily_minutes=daily_minutes,
                    due_word_count=len(due_words),
                    wrong_count=wrong_count,
                    weak_points=[item.knowledge_tag for item in weak_points],
                )
        return PlannerReply(content=self._format_today_tasks(tasks, plan.goal))

    def today_task_snapshot(self, *, user_id: int) -> TodayTaskSnapshot:
        """Ensure today's tasks exist and return plain data for a Feishu card."""
        reply = self._today_tasks(user_id=user_id)
        with self.database.session() as session:
            plan = self.planner_repository.get_active_plan(session, user_id=user_id)
            if plan is None:
                return TodayTaskSnapshot(content=reply.content, goal=None, tasks=[])
            tasks = self.planner_repository.tasks_for_day(
                session, user_id=user_id, due_date=date.today()
            )
            return TodayTaskSnapshot(
                content=reply.content,
                goal=plan.goal,
                tasks=[
                    {
                        "id": task.id,
                        "title": task.title,
                        "description": task.description or "",
                        "estimated_minutes": task.estimated_minutes,
                        "status": task.status,
                    }
                    for task in tasks
                ],
            )

    def complete_task_by_id(self, *, user_id: int, task_id: int) -> PlannerReply:
        return self._complete_task(user_id=user_id, text=f"/task done {task_id}")

    def _create_today_tasks(
        self,
        *,
        session,
        plan,
        user_id: int,
        today: date,
        week: dict[str, object],
        daily_minutes: int,
        due_word_count: int,
        wrong_count: int,
        weak_points: list[str],
    ) -> list:
        tasks = []
        focus_minutes = max(10, daily_minutes - min(due_word_count * 2, 12) - 10)
        tasks.append(
            self.planner_repository.create_task(
                session,
                plan_id=plan.id,
                user_id=user_id,
                due_date=today,
                title=f"Week focus: {week['focus']}",
                description=str(week["milestone"]),
                category="plan_focus",
                estimated_minutes=focus_minutes,
                priority=1,
                details={"week_number": week["week_number"]},
            )
        )
        if due_word_count:
            tasks.append(
                self.planner_repository.create_task(
                    session,
                    plan_id=plan.id,
                    user_id=user_id,
                    due_date=today,
                    title=f"Review {due_word_count} due word(s)",
                    description="Start a spaced vocabulary review in the chat.",
                    category="vocabulary_review",
                    estimated_minutes=min(max(due_word_count * 2, 5), 15),
                    priority=1,
                    details={"due_word_count": due_word_count},
                )
            )
        if wrong_count:
            tasks.append(
                self.planner_repository.create_task(
                    session,
                    plan_id=plan.id,
                    user_id=user_id,
                    due_date=today,
                    title="\u9519\u9898\u5f3a\u5316\u7ec3\u4e60",
                    description=(
                        "\u53d1\u9001\u201c\u518d\u7ec3\u9519\u9898 3\u9053\u201d\uff0c"
                        "\u9488\u5bf9\u6700\u8fd1\u9519\u9898\u751f\u6210\u65b0\u9898\u3002"
                    ),
                    category="wrong_question_review",
                    estimated_minutes=10,
                    priority=2,
                    details={"wrong_count": wrong_count},
                )
            )
        if weak_points:
            tasks.append(
                self.planner_repository.create_task(
                    session,
                    plan_id=plan.id,
                    user_id=user_id,
                    due_date=today,
                    title="\u8584\u5f31\u70b9\u9488\u5bf9\u7ec3\u4e60",
                    description=(
                        "\u53d1\u9001\u201c\u6211\u7684\u8584\u5f31\u70b9\u201d\u67e5\u770b\u5206\u6790\uff1a"
                        + ", ".join(weak_points)
                    ),
                    category="weak_point_practice",
                    estimated_minutes=10,
                    priority=2,
                    details={"weak_points": weak_points},
                )
            )
        return tasks

    def _complete_task(self, *, user_id: int, text: str) -> PlannerReply:
        raw = self._value_after_prefix(text, COMPLETE_PREFIXES)
        match = TASK_ID_PATTERN.search(raw)
        if match is None:
            return PlannerReply(content="请使用：/task done <任务编号>，例如 /task done 12。")
        task_id = int(match.group())
        with self.database.session() as session:
            task = self.planner_repository.mark_task_complete(
                session,
                user_id=user_id,
                task_id=task_id,
            )
            if task is None:
                return PlannerReply(content="没有找到属于你的这个学习任务。")
            self.learning_repository.add_learning_record(
                session,
                user_id=user_id,
                record_type="study_task_completed",
                details={"task_id": task.id, "category": task.category},
            )
        return PlannerReply(content=f"任务 {task_id} 已完成：{task.title}")

    def _progress(self, *, user_id: int) -> PlannerReply:
        today = date.today()
        now = self._utc_now()
        with self.database.session() as session:
            plan = self.planner_repository.get_active_plan(session, user_id=user_id)
            if plan is None:
                return PlannerReply(
                    content="当前没有进行中的学习计划，请先发送 /plan <目标> 12 weeks。"
                )
            total, completed = self.planner_repository.task_totals(
                session,
                user_id=user_id,
                plan_id=plan.id,
            )
            today_tasks = self.planner_repository.tasks_for_day(
                session,
                user_id=user_id,
                due_date=today,
            )
            today_done = sum(task.status == "completed" for task in today_tasks)
            due_words = self.learning_repository.due_vocabulary(
                session,
                user_id=user_id,
                now=now,
                limit=self.settings.review_batch_size,
            )
            weak_points = self.planner_repository.weak_points(session, user_id=user_id)
        elapsed_days = max((today - plan.start_date).days, 0)
        week_number = min(elapsed_days // 7 + 1, plan.duration_weeks)
        percentage = f"{completed / total:.0%}" if total else "0%"
        weak_text = (
            ", ".join(item.knowledge_tag for item in weak_points) if weak_points else "None yet"
        )
        return PlannerReply(
            content="\n".join(
                [
                    "学习进度：",
                    f"学习目标：{plan.goal}",
                    f"当前周数：第 {week_number}/{plan.duration_weeks} 周",
                    f"任务完成度：{completed}/{total}（{percentage}）",
                    f"今日任务：完成 {today_done}/{len(today_tasks)} 项",
                    f"待复习单词：{len(due_words)} 个",
                    f"薄弱知识点：{weak_text}",
                ]
            )
        )

    @staticmethod
    def _is_natural_plan_request(text: str) -> bool:
        if PLAN_INTENT_PATTERN.search(text):
            return True
        planning_verbs = ("\u5236\u5b9a", "\u751f\u6210", "\u5b89\u6392", "\u89c4\u5212")
        learning_terms = (
            "\u5b66\u4e60",
            "\u5b66\u5b8c",
            "\u590d\u4e60",
            "\u7ec3\u4e60",
            "\u5907\u8003",
        )
        return any(verb in text for verb in planning_verbs) and any(
            term in text for term in learning_terms
        )

    @staticmethod
    def _parse_plan_request(text: str) -> tuple[str, int]:
        original = text.strip()
        remainder = original
        matched_prefix = False
        for prefix in PLAN_PREFIXES:
            if remainder.lower().startswith(prefix.lower()):
                remainder = remainder[len(prefix) :].strip(" :\uff1a")
                matched_prefix = True
                break
        if not matched_prefix:
            intent = PLAN_INTENT_PATTERN.search(remainder)
            if intent:
                remainder = remainder[intent.end() :].strip(" :\uff1a\uff0c,.")
            else:
                for verb in ("\u5236\u5b9a", "\u751f\u6210", "\u5b89\u6392", "\u89c4\u5212"):
                    if verb in remainder:
                        remainder = remainder[remainder.find(verb) + len(verb) :]
                        break
            remainder = re.sub(
                r"^(?:\u4e00\u4e0b|\u4e00\u4e2a|\u4e00\u4efd|\u4e00\u5957)\s*", "", remainder
            )
        week_match = WEEK_PATTERN.search(remainder) or WEEK_PATTERN.search(original)
        day_match = DAY_PATTERN.search(remainder) or DAY_PATTERN.search(original)
        if week_match:
            duration_weeks = min(max(int(week_match.group(1)), 1), 16)
        elif day_match:
            duration_days = int(day_match.group(1))
            duration_weeks = max(1, (duration_days + 6) // 7)
        else:
            duration_weeks = 12
        goal = WEEK_PATTERN.sub(" ", remainder, count=1)
        if day_match:
            goal = DAY_PATTERN.sub(" ", goal, count=1)
        goal = goal.strip(" ,;\uff0c\uff1b.")
        placeholders = {
            "",
            "\u4e00\u4e2a\u8ba1\u5212",
            "\u4e00\u4e2a\u5b66\u4e60\u8ba1\u5212",
            "\u6211\u7684\u8ba1\u5212",
            "\u8ba1\u5212",
            "\u5b66\u4e60\u8ba1\u5212",
            "\u5236\u5b9a\u8ba1\u5212",
        }
        if goal in placeholders:
            goal = ""
        elif day_match:
            goal = f"{goal}（目标周期：{day_match.group(1)}天）"
        return goal, duration_weeks

    @staticmethod
    def _should_use_rag(text: str) -> bool:
        explicit_material_terms = (
            "\u6559\u6750",
            "\u7b14\u8bb0",
            "\u6839\u636e",
            "\u6309\u7167",
            "\u7b2c",
            ".pdf",
            ".md",
        )
        return any(term in text.lower() for term in explicit_material_terms)

    @staticmethod
    def _source_names(references: list[SearchResult]) -> list[str]:
        names: list[str] = []
        for item in references:
            if item.source_name not in names:
                names.append(item.source_name)
        return names

    @staticmethod
    def _target_days(goal: str) -> int | None:
        match = TARGET_DAYS_PATTERN.search(goal)
        return int(match.group(1)) if match else None

    @staticmethod
    def _format_plan(
        *, goal: str, overview: str, weeks: list[dict[str, object]], source_names: list[str]
    ) -> str:
        target_days = PlannerService._target_days(goal)
        duration_label = f"{target_days} 天" if target_days else f"{len(weeks)} 周"
        lines = [
            "学习计划已创建：",
            f"学习目标：{goal}",
            f"计划周期：{duration_label}",
            f"计划概览：{overview}",
        ]
        preview = weeks[:4]
        for week in preview:
            phase_label = "阶段" if target_days and target_days < 7 else "周"
            title = f"第 {week['week_number']} {phase_label}：{week['focus']}"
            milestone = f"阶段目标：{week['milestone']}"
            lines.append(
                f"{title} —— {milestone}"
            )
        if len(weeks) > len(preview):
            lines.append(f"……另外还有 {len(weeks) - len(preview)} 个学习阶段。")
        lines.append("发送“今日任务”或输入 /today，即可生成今天的学习任务。")
        if source_names:
            lines.append("参考资料：\n" + "\n".join(f"- {name}" for name in source_names))
        return "\n".join(lines)

    @staticmethod
    def _format_today_tasks(tasks, goal: str) -> str:
        total_minutes = sum(task.estimated_minutes for task in tasks)
        lines = ["今日学习任务：", f"学习目标：{goal}"]
        for task in tasks:
            status = "已完成" if task.status == "completed" else "待完成"
            lines.append(f"{task.id}. [{status}] {task.title}（约 {task.estimated_minutes} 分钟）")
            if task.description:
                lines.append(f"   {task.description}")
        lines.append(f"预计总用时：{total_minutes} 分钟")
        lines.append("完成任务：输入 /task done <任务编号>，或发送“完成任务 <任务编号>”。")
        return "\n".join(lines)

    @staticmethod
    def _value_after_prefix(text: str, prefixes: tuple[str, ...]) -> str:
        lowered = text.lower()
        for prefix in prefixes:
            if lowered.startswith(prefix.lower()):
                return text[len(prefix) :].strip(" :\uff1a")
        return ""

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(UTC).replace(tzinfo=None)
