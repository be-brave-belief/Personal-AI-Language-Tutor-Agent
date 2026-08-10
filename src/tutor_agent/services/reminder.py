from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tutor_agent.config import Settings
from tutor_agent.db import Database
from tutor_agent.repositories import ReminderRepository, TutorRepository
from tutor_agent.services.planner import PlannerService

logger = logging.getLogger(__name__)
TIME_PATTERN = re.compile(r"(?:^|\s)([01]?\d|2[0-3])[:：]([0-5]\d)(?:\s|$)")


@dataclass(frozen=True)
class ReminderReply:
    content: str


ReminderSender = Callable[[str, str], Awaitable[None]]


class ReminderService:
    """Stores reminder preferences and periodically sends today's task message."""

    def __init__(
        self,
        *,
        settings: Settings,
        database: Database,
        repository: ReminderRepository,
        tutor_repository: TutorRepository,
        planner: PlannerService,
    ) -> None:
        self.settings = settings
        self.database = database
        self.repository = repository
        self.tutor_repository = tutor_repository
        self.planner = planner

    async def try_handle(self, *, user_id: int, text: str) -> ReminderReply | None:
        normalized = text.strip()
        lowered = normalized.lower()
        if lowered in {"/remind off", "/reminder off", "关闭提醒", "停止提醒"}:
            return self._disable(user_id)
        if lowered in {"/remind status", "/reminder status", "查看提醒", "提醒状态"}:
            return self._status(user_id)
        if lowered.startswith(("/remind", "/reminder", "设置提醒", "开启提醒")):
            return self._enable(user_id, normalized)
        return None

    def _enable(self, user_id: int, text: str) -> ReminderReply:
        match = TIME_PATTERN.search(text)
        if match is None:
            return ReminderReply(
                "请提供提醒时间，例如：设置提醒 20:00，或输入 /remind 20:00。"
            )
        reminder_time = f"{int(match.group(1)):02d}:{match.group(2)}"
        with self.database.session() as session:
            setting = self.repository.get_or_create(session, user_id=user_id)
            setting.enabled = True
            setting.reminder_time = reminder_time
            setting.timezone = self.settings.reminder_timezone
            setting.last_sent_date = None
        return ReminderReply(
            f"每日学习提醒已开启：每天 {reminder_time}（{self.settings.reminder_timezone}）。\n"
            "到时间后我会把今日任务发到飞书。"
        )

    def _disable(self, user_id: int) -> ReminderReply:
        with self.database.session() as session:
            setting = self.repository.get_or_create(session, user_id=user_id)
            setting.enabled = False
        return ReminderReply("每日学习提醒已关闭。")

    def _status(self, user_id: int) -> ReminderReply:
        with self.database.session() as session:
            setting = self.repository.get_or_create(session, user_id=user_id)
        if not setting.enabled or not setting.reminder_time:
            return ReminderReply("每日学习提醒当前未开启。")
        return ReminderReply(
            f"每日学习提醒：已开启，每天 {setting.reminder_time}（{setting.timezone}）。"
        )

    async def dispatch_due(self, sender: ReminderSender, *, now: datetime | None = None) -> int:
        """Send due reminders once per local calendar day; returns the sent count."""
        now = now or datetime.now(UTC)
        recipients: list[tuple[int, int, str, object]] = []
        with self.database.session() as session:
            settings = list(self.repository.list_enabled(session))
            for setting in settings:
                timezone_info = self._resolve_timezone(setting.timezone)
                if timezone_info is None:
                    logger.warning(
                        "invalid_reminder_timezone", extra={"timezone": setting.timezone}
                    )
                    continue
                local_now = now.astimezone(timezone_info)
                if setting.reminder_time != local_now.strftime("%H:%M"):
                    continue
                if setting.last_sent_date == local_now.date():
                    continue
                user = self.tutor_repository.get_user(session, user_id=setting.user_id)
                if user is not None:
                    recipients.append(
                        (setting.id, setting.user_id, user.feishu_open_id, local_now.date())
                    )

        sent = 0
        for setting_id, user_id, open_id, local_date in recipients:
            try:
                await sender(open_id, self.planner._today_tasks(user_id=user_id).content)
            except Exception:
                logger.exception("scheduled_reminder_send_failed", extra={"open_id": open_id})
                continue
            with self.database.session() as session:
                self.repository.mark_sent(session, setting_id=setting_id, sent_date=local_date)
            sent += 1
        return sent

    @staticmethod
    def _resolve_timezone(name: str):
        try:
            return ZoneInfo(name)
        except ZoneInfoNotFoundError:
            # Windows Python installations commonly omit the IANA zone database.
            # China Standard Time has no daylight-saving transitions, so this fallback
            # keeps the default local-only deployment working without an extra package.
            if name == "Asia/Shanghai":
                return timezone(timedelta(hours=8), name="CST")
            return None


class ReminderScheduler:
    def __init__(self, service: ReminderService, sender: ReminderSender, interval: float = 20.0):
        self.service = service
        self.sender = sender
        self.interval = interval
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop.clear()
            self._task = asyncio.create_task(self._run(), name="study-reminder-scheduler")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task
            self._task = None

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                await self.service.dispatch_due(self.sender)
            except Exception:
                logger.exception("reminder_scheduler_iteration_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval)
            except TimeoutError:
                continue
