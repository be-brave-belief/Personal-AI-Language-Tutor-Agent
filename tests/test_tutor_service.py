from sqlalchemy import select

from tutor_agent.db import Message
from tutor_agent.schemas import IncomingMessage
from tutor_agent.services.homework import HomeworkReply
from tutor_agent.services.tutor import TutorService


def message(event_id: str, text: str) -> IncomingMessage:
    return IncomingMessage(
        event_id=event_id,
        message_id=f"msg-{event_id}",
        open_id="ou_test",
        chat_id="oc_test",
        chat_type="p2p",
        message_type="text",
        text=text,
        sender_name="Tester",
    )


async def test_text_message_creates_user_messages_and_model_reply(tutor, fake_ollama):
    reply = await tutor.respond(message("event-1", "What does te iru mean?"))

    assert reply is not None
    assert reply.content == "test reply"
    assert reply.detected_language == "en"
    assert len(fake_ollama.requests) == 1
    assert fake_ollama.requests[0][-1] == {"role": "user", "content": "What does te iru mean?"}


async def test_duplicate_event_is_ignored(tutor):
    first = await tutor.respond(message("event-duplicate", "hello"))
    duplicate = await tutor.respond(message("event-duplicate", "hello"))

    assert first is not None
    assert duplicate is None


async def test_clear_command_removes_prior_history(tutor, fake_ollama):
    await tutor.respond(message("event-1", "first question"))
    cleared = await tutor.respond(message("event-2", "/clear"))
    await tutor.respond(message("event-3", "second question"))

    assert cleared is not None
    assert "\u5df2\u6e05\u9664" in cleared.content
    latest_request = fake_ollama.requests[-1]
    assert latest_request[-1] == {"role": "user", "content": "second question"}
    assert all(item["content"] != "first question" for item in latest_request)


async def test_group_messages_are_ignored(tutor):
    incoming = message("event-group", "hello")
    ignored = incoming.__class__(**{**incoming.__dict__, "chat_type": "group"})
    assert await tutor.respond(ignored) is None


async def test_status_command_reports_message_count(tutor):
    await tutor.respond(message("event-1", "hello"))
    status = await tutor.respond(message("event-2", "/status"))
    assert status is not None
    assert "\u5df2\u4fdd\u5b58" in status.content


class FakeHomeworkHandler:
    async def analyze(self, *, user_id, message_id, image_bytes):
        assert image_bytes == b"image-bytes"
        return HomeworkReply(content="\u56fe\u7247\u6279\u6539\u5b8c\u6210")


async def test_private_image_is_persisted_and_processed_once(database, repository, fake_ollama):
    service = TutorService(
        database=database,
        repository=repository,
        ollama=fake_ollama,
        history_turns=2,
        homework_handler=FakeHomeworkHandler(),
    )
    incoming = IncomingMessage(
        event_id="event-image-1",
        message_id="msg-image-1",
        open_id="ou_image",
        chat_id="oc_image",
        chat_type="p2p",
        message_type="image",
        text="",
        image_key="img_key",
    )

    reply = await service.respond_image(incoming, b"image-bytes")
    duplicate = await service.respond_image(incoming, b"image-bytes")

    assert reply is not None
    assert "\u6279\u6539\u5b8c\u6210" in reply.content
    assert duplicate is None
    with database.session() as session:
        messages = session.scalars(select(Message).order_by(Message.id)).all()
    expected_messages = ["[\u56fe\u7247\u4f5c\u4e1a]", "\u56fe\u7247\u6279\u6539\u5b8c\u6210"]
    assert [item.content for item in messages] == expected_messages


class FakeConversationCoachHandler:
    async def try_handle(self, *, user_id, conversation_id, text):
        if text == "\u5f00\u59cb\u65e5\u8bed\u4f1a\u8bdd":
            from tutor_agent.services.conversation import ConversationCoachReply

            return ConversationCoachReply(content="\u4f1a\u8bdd\u5f00\u59cb")
        return None


async def test_conversation_coach_routes_before_general_tutor(database, repository, fake_ollama):
    service = TutorService(
        database=database,
        repository=repository,
        ollama=fake_ollama,
        history_turns=2,
        conversation_coach_handler=FakeConversationCoachHandler(),
    )

    start_command = "\u5f00\u59cb\u65e5\u8bed\u4f1a\u8bdd"
    reply = await service.respond(message("event-conversation", start_command))

    assert reply is not None
    assert "\u4f1a\u8bdd\u5f00\u59cb" in reply.content
    assert not fake_ollama.requests
