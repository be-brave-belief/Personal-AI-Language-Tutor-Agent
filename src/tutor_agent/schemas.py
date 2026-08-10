from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class IncomingMessage:
    event_id: str
    message_id: str
    open_id: str
    chat_id: str
    chat_type: str
    message_type: str
    text: str
    sender_name: str | None = None
    image_key: str | None = None


MessageRole = Literal["user", "assistant", "system"]
