from sqlalchemy import select

from tutor_agent.config import Settings
from tutor_agent.db import LearningPlan, StudyTask
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import LearningRepository, PlannerRepository, TutorRepository
from tutor_agent.services.planner import PlannerService


class FakePlannerOllama:
    async def chat_json(self, messages, schema):
        return {
            "overview": "Build grammar, vocabulary, and reading habits.",
            "weeks": [
                {
                    "week_number": 1,
                    "focus": "te iru grammar and core vocabulary",
                    "milestone": "Complete a focused grammar quiz.",
                },
                {
                    "week_number": 2,
                    "focus": "reading practice",
                    "milestone": "Read one short passage accurately.",
                },
            ],
        }


class FakeRetriever:
    async def retrieve(self, query):
        return [
            SearchResult(
                text="A study plan excerpt from local material.",
                source_name="study-guide.pdf",
                location="Page 2",
                score=0.9,
            )
        ]


def create_user(database):
    repository = TutorRepository()
    with database.session() as session:
        return repository.get_or_create_user(session, open_id="ou_plan").id


def build_service(database):
    settings = Settings(DATABASE_URL=str(database.engine.url))
    return PlannerService(
        settings=settings,
        database=database,
        planner_repository=PlannerRepository(),
        learning_repository=LearningRepository(),
        ollama=FakePlannerOllama(),
        retriever=FakeRetriever(),
    )


async def test_plan_today_tasks_completion_and_progress(database):
    user_id = create_user(database)
    service = build_service(database)
    learning_repository = LearningRepository()
    with database.session() as session:
        learning_repository.update_profile_field(
            session,
            user_id=user_id,
            field="goal",
            value="Pass JLPT N2",
        )
        learning_repository.update_profile_field(
            session,
            user_id=user_id,
            field="daily_minutes",
            value=30,
        )

    plan_reply = await service.try_handle(
        user_id=user_id,
        text="\u6839\u636e\u6211\u7684\u6559\u6750\u5236\u5b9a\u5b66\u4e60\u8ba1\u5212 2\u5468",
    )
    today_reply = await service.try_handle(user_id=user_id, text="/today")

    assert plan_reply is not None
    assert "\u5b66\u4e60\u8ba1\u5212\u5df2\u521b\u5efa" in plan_reply.content
    assert "\u53c2\u8003\u8d44\u6599" in plan_reply.content
    assert "study-guide.pdf" in plan_reply.content
    assert today_reply is not None
    assert "\u4eca\u65e5\u5b66\u4e60\u4efb\u52a1" in today_reply.content

    with database.session() as session:
        plan = session.scalar(select(LearningPlan))
        task = session.scalar(select(StudyTask).order_by(StudyTask.id.asc()))
    assert plan is not None and plan.duration_weeks == 2
    assert task is not None

    complete_reply = await service.try_handle(user_id=user_id, text=f"/task done {task.id}")
    progress_reply = await service.try_handle(user_id=user_id, text="/progress")

    assert complete_reply is not None and "\u5df2\u5b8c\u6210" in complete_reply.content
    assert progress_reply is not None
    assert "\u4efb\u52a1\u5b8c\u6210\u5ea6\uff1a1/1\uff08100%\uff09" in progress_reply.content


def test_natural_short_plan_request_is_recognized_without_rag():
    from tutor_agent.services.planner import PlannerService

    goal, weeks = PlannerService._parse_plan_request(
        "\u4f60\u5e2e\u6211\u5236\u5b9a\u4e00\u4e0b2\u5929\u5b66\u5b8c\u4e94\u5341\u97f3\u56fe"
    )

    assert weeks == 1
    assert "\u76ee\u6807\u5468\u671f\uff1a2\u5929" in goal
    assert "\u4e94\u5341\u97f3\u56fe" in goal
    assert (
        PlannerService._is_natural_plan_request(
            "\u4f60\u5e2e\u6211\u5236\u5b9a\u4e00\u4e0b2\u5929\u5b66\u5b8c\u4e94\u5341\u97f3\u56fe"
        )
        is True
    )


def test_plan_placeholder_is_not_saved_as_a_learning_goal():
    goal, weeks = PlannerService._parse_plan_request("\u5236\u5b9a\u8ba1\u5212 2\u5929")

    assert goal == ""
    assert weeks == 1


def test_short_plan_uses_a_phase_label_instead_of_a_week_label():
    weeks = [
        {
            "week_number": 1,
            "focus": "\u5047\u540d",
            "milestone": "\u5b8c\u6210\u5c0f\u6d4b\u9a8c",
        }
    ]
    content = PlannerService._format_plan(
        goal="\u5b66\u5b8c\u4e94\u5341\u97f3\u56fe\uff08\u76ee\u6807\u5468\u671f\uff1a2\u5929\uff09",
        overview="\u5728\u4e24\u5929\u5185\u5b8c\u6210\u4e24\u7ec4\u5047\u540d\u5b66\u4e60\u3002",
        weeks=weeks,
        source_names=[],
    )

    assert "\u8ba1\u5212\u5468\u671f\uff1a2 \u5929" in content
    assert "\u7b2c 1 \u9636\u6bb5" in content
    assert "\u7b2c 1 \u5468" not in content
