from datetime import UTC, datetime

from tutor_agent.config import Settings
from tutor_agent.repositories import ReminderRepository, TutorRepository
from tutor_agent.services.planner import PlannerReply
from tutor_agent.services.reminder import ReminderService


class FakePlanner:
    def _today_tasks(self, *, user_id: int) -> PlannerReply:
        return PlannerReply(content=f"\u4eca\u65e5\u5b66\u4e60\u4efb\u52a1 for {user_id}")


def create_user(database):
    repository = TutorRepository()
    with database.session() as session:
        return repository.get_or_create_user(session, open_id="ou_reminder").id


async def test_reminder_preference_and_once_per_day_dispatch(database):
    user_id = create_user(database)
    service = ReminderService(
        settings=Settings(DATABASE_URL=str(database.engine.url)),
        database=database,
        repository=ReminderRepository(),
        tutor_repository=TutorRepository(),
        planner=FakePlanner(),
    )

    enabled = await service.try_handle(user_id=user_id, text="/remind 20:00")
    assert enabled is not None
    assert "20:00" in enabled.content

    sent: list[tuple[str, str]] = []

    async def sender(open_id: str, content: str) -> None:
        sent.append((open_id, content))

    now = datetime(2026, 8, 7, 12, 0, tzinfo=UTC)  # 20:00 in Asia/Shanghai
    assert await service.dispatch_due(sender, now=now) == 1
    assert sent == [("ou_reminder", "\u4eca\u65e5\u5b66\u4e60\u4efb\u52a1 for 1")]
    assert await service.dispatch_due(sender, now=now) == 0


async def test_reminder_can_be_disabled(database):
    user_id = create_user(database)
    service = ReminderService(
        settings=Settings(DATABASE_URL=str(database.engine.url)),
        database=database,
        repository=ReminderRepository(),
        tutor_repository=TutorRepository(),
        planner=FakePlanner(),
    )

    await service.try_handle(user_id=user_id, text="\u8bbe\u7f6e\u63d0\u9192 08:30")
    disabled = await service.try_handle(user_id=user_id, text="\u5173\u95ed\u63d0\u9192")
    status = await service.try_handle(user_id=user_id, text="\u67e5\u770b\u63d0\u9192")

    assert disabled is not None and "\u5df2\u5173\u95ed" in disabled.content
    assert status is not None and "\u672a\u5f00\u542f" in status.content
