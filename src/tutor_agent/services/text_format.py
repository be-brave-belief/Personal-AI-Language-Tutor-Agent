from __future__ import annotations

import html
import re

_MARKDOWN_FENCE_RE = re.compile(r"```(?:[\w+-]+)?\s*", re.IGNORECASE)
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_MARKDOWN_QUOTE_RE = re.compile(r"^\s*>\s?", re.MULTILINE)
_MARKDOWN_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_MARKDOWN_TABLE_DIVIDER_RE = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$",
    re.MULTILINE,
)
_BULLET = chr(0x2022) + " "
_FULLWIDTH_LEFT_PAREN = chr(0xFF08)
_FULLWIDTH_RIGHT_PAREN = chr(0xFF09)
_DIVIDER = chr(0x2500) * 8


def to_plain_text(value: str) -> str:
    """Convert model-generated Markdown-ish text into comfortable Feishu plain text."""
    text = html.unescape(str(value or "")).replace("\r\n", "\n")
    text = _MARKDOWN_FENCE_RE.sub("", text)
    text = text.replace("```", "")
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = _MARKDOWN_LINK_RE.sub(
        lambda match: f"{match.group(1)}{_FULLWIDTH_LEFT_PAREN}{match.group(2)}"
        f"{_FULLWIDTH_RIGHT_PAREN}",
        text,
    )
    text = _MARKDOWN_HEADING_RE.sub("", text)
    text = _MARKDOWN_QUOTE_RE.sub("", text)
    text = _MARKDOWN_TABLE_DIVIDER_RE.sub("", text)
    text = _MARKDOWN_BULLET_RE.sub(_BULLET, text)
    text = text.replace("|", f" {_BULLET.strip()} ")

    # Remove emphasis/strike markers while retaining their actual content.
    text = re.sub(r"\*\*|__|~~", "", text)
    text = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", text)
    text = re.sub(r"^\s*[-=]{3,}\s*$", _DIVIDER, text, flags=re.MULTILINE)

    # Keep replies compact and avoid large empty gaps in a chat window.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
