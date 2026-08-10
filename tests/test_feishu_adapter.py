import json
from types import SimpleNamespace

from tutor_agent.integrations.feishu import FeishuGateway, FeishuLongConnection


def fake_event(*, chat_type: str = "p2p", message_type: str = "text"):
    content = (
        {"image_key": "img_from_feishu"}
        if message_type == "image"
        else {"text": "What does this phrase mean?"}
    )
    return SimpleNamespace(
        header=SimpleNamespace(event_id="event-from-feishu"),
        event=SimpleNamespace(
            message=SimpleNamespace(
                message_id="message-from-feishu",
                chat_id="chat-from-feishu",
                chat_type=chat_type,
                message_type=message_type,
                content=json.dumps(content),
            ),
            sender=SimpleNamespace(sender_id=SimpleNamespace(open_id="ou_from_feishu")),
        ),
    )


async def test_fake_feishu_event_drives_tutor_flow(tutor):
    incoming = FeishuLongConnection._parse_event(fake_event())

    assert incoming is not None
    assert incoming.open_id == "ou_from_feishu"
    reply = await tutor.respond(incoming)
    assert reply is not None
    assert reply.content == "test reply"


def test_feishu_adapter_accepts_private_image_and_rejects_non_private_messages():
    assert FeishuLongConnection._parse_event(fake_event(chat_type="group")) is None
    image = FeishuLongConnection._parse_event(fake_event(message_type="image"))
    assert image is not None
    assert image.text == ""
    assert image.image_key == "img_from_feishu"


def test_feishu_gateway_normalizes_every_text_reply_before_sending(monkeypatch):
    gateway = object.__new__(FeishuGateway)
    captured = {}

    def fake_send_message(*, open_id, msg_type, content):
        captured.update(open_id=open_id, msg_type=msg_type, content=content)

    monkeypatch.setattr(gateway, "_send_message", fake_send_message)
    markdown_reply = "## \u6807\u9898\n**\u91cd\u70b9**\uff1a`\u3066\u3044\u308b`"
    gateway.send_text(open_id="ou_plain", content=markdown_reply)

    assert captured["open_id"] == "ou_plain"
    assert captured["msg_type"] == "text"
    assert captured["content"]["text"] == "\u6807\u9898\n\u91cd\u70b9\uff1a\u3066\u3044\u308b"
