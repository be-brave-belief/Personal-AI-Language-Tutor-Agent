from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import lark_oapi as lark
from lark_oapi import ws
from lark_oapi.api.im.v1 import (
    CreateMessageRequest,
    CreateMessageRequestBody,
    GetMessageResourceRequest,
    P2ImMessageReceiveV1,
)
from lark_oapi.event.callback.model.p2_card_action_trigger import (
    P2CardActionTrigger,
    P2CardActionTriggerResponse,
)

from tutor_agent.schemas import IncomingMessage
from tutor_agent.services.text_format import to_plain_text

logger = logging.getLogger(__name__)
MessageHandler = Callable[[IncomingMessage], Awaitable[None]]


@dataclass(frozen=True)
class CardAction:
    open_id: str
    action: str
    task_id: int | None = None


CardActionHandler = Callable[[CardAction], Awaitable[None]]


def build_today_task_card(*, goal: str | None, tasks: list[dict[str, object]]) -> dict[str, object]:
    """Create an interactive card whose visible text contains no Markdown syntax."""
    if goal is None:
        return {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": "\u4eca\u65e5\u5b66\u4e60\u4efb\u52a1"},
                "template": "orange",
            },
            "elements": [
                {
                    "tag": "div",
                    "text": {
                        "tag": "plain_text",
                        "content": (
                            "\u8fd8\u6ca1\u6709\u8fdb\u884c\u4e2d\u7684\u5b66\u4e60\u8ba1\u5212\u3002\n\n"
                            "\u53d1\u9001 /plan <\u76ee\u6807> 12 weeks "
                            "\u5148\u521b\u5efa\u8ba1\u5212\u3002"
                        ),
                    },
                }
            ],
        }

    total_minutes = sum(int(task["estimated_minutes"]) for task in tasks)
    completed = sum(task["status"] == "completed" for task in tasks)
    elements: list[dict[str, object]] = [
        {
            "tag": "div",
            "text": {
                "tag": "plain_text",
                "content": (
                    f"\u5b66\u4e60\u76ee\u6807\uff1a{goal}\n"
                    f"\u4eca\u65e5\u8fdb\u5ea6\uff1a{completed}/{len(tasks)} \u9879\u5b8c\u6210\n"
                    f"\u9884\u8ba1\u603b\u7528\u65f6\uff1a{total_minutes} \u5206\u949f"
                ),
            },
        },
        {"tag": "hr"},
    ]
    for task in tasks:
        status = (
            "\u2705 \u5df2\u5b8c\u6210"
            if task["status"] == "completed"
            else "\u2b1c \u5f85\u5b8c\u6210"
        )
        content = (
            f"{status}  {task['title']}\n"
            f"{task['description']}\n"
            f"\u9884\u8ba1\uff1a{task['estimated_minutes']} \u5206\u949f"
        )
        elements.append(
            {"tag": "div", "text": {"tag": "plain_text", "content": content}}
        )
        if task["status"] != "completed":
            elements.append(
                {
                    "tag": "action",
                    "actions": [
                        {
                            "tag": "button",
                            "text": {
                                "tag": "plain_text",
                                "content": "\u6807\u8bb0\u4e3a\u5b8c\u6210",
                            },
                            "type": "primary",
                            "value": {"action": "complete_task", "task_id": task["id"]},
                        }
                    ],
                }
            )
    elements.append(
        {
            "tag": "action",
            "actions": [
                {
                    "tag": "button",
                    "text": {
                        "tag": "plain_text",
                        "content": "\u5237\u65b0\u4eca\u65e5\u4efb\u52a1",
                    },
                    "value": {"action": "refresh_today"},
                }
            ],
        }
    )
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": "\u4eca\u65e5\u5b66\u4e60\u4efb\u52a1"},
            "template": "blue",
        },
        "elements": elements,
    }


class FeishuGateway:
    """Minimal outbound text sender for a Feishu custom app."""

    def __init__(self, app_id: str, app_secret: str) -> None:
        self.client = lark.Client.builder().app_id(app_id).app_secret(app_secret).build()

    def send_text(self, *, open_id: str, content: str) -> None:
        # Feishu text messages do not render Markdown reliably; normalize every
        # outbound reply at the integration boundary.
        self._send_message(
            open_id=open_id,
            msg_type="text",
            content={"text": to_plain_text(content)},
        )

    def send_card(self, *, open_id: str, card: dict[str, object]) -> None:
        self._send_message(open_id=open_id, msg_type="interactive", content=card)

    def download_image(self, *, message_id: str, image_key: str) -> bytes:
        """Download an inbound Feishu image into memory only; callers never persist it."""
        request = (
            GetMessageResourceRequest.builder()
            .message_id(message_id)
            .file_key(image_key)
            .type("image")
            .build()
        )
        response = self.client.im.v1.message_resource.get(request)
        if not response.success():
            raise RuntimeError(f"Unable to download Feishu image: {response.code}")
        stream = response.file
        if stream is None:
            raise RuntimeError("Feishu returned no image data.")
        data = stream.read()
        if not isinstance(data, bytes) or not data:
            raise RuntimeError("Feishu returned empty image data.")
        return data

    def _send_message(self, *, open_id: str, msg_type: str, content: dict[str, object]) -> None:
        request = (
            CreateMessageRequest.builder()
            .receive_id_type("open_id")
            .request_body(
                CreateMessageRequestBody.builder()
                .receive_id(open_id)
                .msg_type(msg_type)
                .content(json.dumps(content, ensure_ascii=False))
                .build()
            )
            .build()
        )
        response = self.client.im.v1.message.create(request)
        if not response.success():
            raise RuntimeError(
                f"Feishu message send failed: code={response.code}, msg={response.msg}"
            )


class FeishuLongConnection:
    """Receives Feishu events via long connection and schedules async application work."""

    def __init__(
        self,
        *,
        app_id: str,
        app_secret: str,
        loop: asyncio.AbstractEventLoop,
        handler: MessageHandler,
        card_action_handler: CardActionHandler | None = None,
    ) -> None:
        self.app_id = app_id
        self.app_secret = app_secret
        self.loop = loop
        self.handler = handler
        self.card_action_handler = card_action_handler
        self.gateway = FeishuGateway(app_id, app_secret)
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        event_handler = (
            lark.EventDispatcherHandler.builder("", "")
            .register_p2_im_message_receive_v1(self._on_message)
            .register_p2_card_action_trigger(self._on_card_action)
            .build()
        )
        client = ws.Client(self.app_id, self.app_secret, event_handler=event_handler)
        self._thread = threading.Thread(
            target=client.start, name="feishu-long-connection", daemon=True
        )
        self._thread.start()
        logger.info("feishu_long_connection_started")

    def _on_message(self, data: P2ImMessageReceiveV1) -> None:
        try:
            incoming = self._parse_event(data)
            if incoming is None:
                return
            future = asyncio.run_coroutine_threadsafe(self.handler(incoming), self.loop)
            future.add_done_callback(self._log_background_exception)
        except Exception:
            logger.exception("feishu_event_parse_failed")

    def _on_card_action(self, data: P2CardActionTrigger) -> P2CardActionTriggerResponse:
        action = self._parse_card_action(data)
        if action is None or self.card_action_handler is None:
            return P2CardActionTriggerResponse({})
        try:
            future = asyncio.run_coroutine_threadsafe(self.card_action_handler(action), self.loop)
            future.add_done_callback(self._log_background_exception)
            return P2CardActionTriggerResponse(
                {
                    "toast": {
                        "type": "info",
                        "content": "\u6b63\u5728\u66f4\u65b0\u4eca\u65e5\u4efb\u52a1\u2026",
                    }
                }
            )
        except Exception:
            logger.exception("feishu_card_action_schedule_failed")
            return P2CardActionTriggerResponse(
                {
                    "toast": {
                        "type": "error",
                        "content": (
                            "\u4efb\u52a1\u5904\u7406\u5931\u8d25\uff0c"
                            "\u8bf7\u7a0d\u540e\u91cd\u8bd5\u3002"
                        ),
                    }
                }
            )

    @staticmethod
    def _log_background_exception(future) -> None:
        try:
            future.result()
        except Exception:
            logger.exception("feishu_background_processing_failed")

    @staticmethod
    def _parse_event(data: P2ImMessageReceiveV1) -> IncomingMessage | None:
        event = data.event
        message = event.message
        if message.chat_type != "p2p" or message.message_type not in {"text", "image"}:
            return None
        try:
            content = json.loads(message.content)
        except (TypeError, json.JSONDecodeError):
            logger.warning("feishu_message_content_invalid")
            return None

        if message.message_type == "text":
            text = str(content.get("text", "")).strip()
            if not text:
                return None
            image_key = None
        else:
            text = ""
            image_key = content.get("image_key")
            if not isinstance(image_key, str) or not image_key.strip():
                return None

        return IncomingMessage(
            event_id=data.header.event_id,
            message_id=message.message_id,
            open_id=event.sender.sender_id.open_id,
            chat_id=message.chat_id,
            chat_type=message.chat_type,
            message_type=message.message_type,
            text=text,
            image_key=image_key,
        )

    @staticmethod
    def _parse_card_action(data: P2CardActionTrigger) -> CardAction | None:
        event = data.event
        operator = getattr(event, "operator", None)
        action = getattr(event, "action", None)
        open_id = getattr(operator, "open_id", None)
        value: Any = getattr(action, "value", None)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                return None
        if not isinstance(value, dict) or not isinstance(open_id, str):
            return None
        action_name = value.get("action")
        if action_name not in {"complete_task", "refresh_today"}:
            return None
        task_id = value.get("task_id")
        if action_name == "complete_task":
            try:
                task_id = int(task_id)
            except (TypeError, ValueError):
                return None
        else:
            task_id = None
        return CardAction(open_id=open_id, action=action_name, task_id=task_id)
