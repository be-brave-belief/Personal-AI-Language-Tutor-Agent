from types import SimpleNamespace

from tutor_agent.integrations.feishu import FeishuLongConnection, build_today_task_card


def test_today_task_card_contains_completion_and_refresh_actions():
    card = build_today_task_card(
        goal="JLPT N3",
        tasks=[
            {
                "id": 7,
                "title": "Review vocabulary",
                "description": "Review five words",
                "estimated_minutes": 10,
                "status": "pending",
            }
        ],
    )

    actions = [
        action
        for element in card["elements"]
        if element["tag"] == "action"
        for action in element["actions"]
    ]
    assert {action["value"]["action"] for action in actions} == {
        "complete_task",
        "refresh_today",
    }
    assert actions[0]["value"]["task_id"] == 7
    visible_text = "\n".join(
        str(element.get("text", {}).get("content", ""))
        for element in card["elements"]
        if element.get("tag") == "div"
    )
    assert "**" not in visible_text
    assert "markdown" not in {element.get("tag") for element in card["elements"]}


def test_card_action_parser_accepts_owned_task_action():
    event = SimpleNamespace(
        operator=SimpleNamespace(open_id="ou_card"),
        action=SimpleNamespace(value={"action": "complete_task", "task_id": "11"}),
    )
    action = FeishuLongConnection._parse_card_action(SimpleNamespace(event=event))

    assert action is not None
    assert action.open_id == "ou_card"
    assert action.action == "complete_task"
    assert action.task_id == 11


def test_card_action_parser_rejects_unknown_action():
    event = SimpleNamespace(
        operator=SimpleNamespace(open_id="ou_card"),
        action=SimpleNamespace(value={"action": "delete_all"}),
    )
    assert FeishuLongConnection._parse_card_action(SimpleNamespace(event=event)) is None
