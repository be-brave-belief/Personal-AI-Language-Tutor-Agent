from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
from collections.abc import Sequence
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx

from tutor_agent.config import Settings
from tutor_agent.db import Database
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import WebSearchRepository

logger = logging.getLogger(__name__)


class WebSearchError(RuntimeError):
    """Raised when a configured web provider cannot return safe search results."""


@dataclass(frozen=True)
class WebSource:
    source_name: str
    url: str
    text: str
    host: str


@dataclass(frozen=True)
class WebResearchDecision:
    user_message: str | None = None
    sources: tuple[WebSource, ...] = ()


class _TextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() in self._SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self.parts)).strip()


class WebResearchService:
    """RAG fallback search with explicit user consent and trusted-domain filtering."""

    _QUERY_PREFIXES = (
        "/web",
        "/search",
        "\u8054\u7f51\u67e5\u8be2",
        "\u8054\u7f51\u67e5",
        "\u67e5\u7f51\u9875",
        "\u7f51\u4e0a\u67e5",
    )
    _CONFIRMATIONS = {"/web", "/search", "\u8054\u7f51\u67e5", "\u8054\u7f51\u67e5\u8be2"}
    _STATUS_COMMANDS = {"/web status", "\u8054\u7f51\u72b6\u6001"}
    _KNOWLEDGE_PATTERN = re.compile(
        r"(?:\u4ec0\u4e48\u610f\u601d|\u662f\u4ec0\u4e48|\u600e\u4e48\u7528|\u7528\u6cd5|\u8bed\u6cd5|\u5355\u8bcd|"
        r"\u8bcd\u4e49|\u89e3\u91ca|\u7ffb\u8bd1|\u4e3a\u4ec0\u4e48|\u533a\u522b|\u6587\u5316|\u8d44\u6599|\u67e5\u4e00\u4e0b|"
        r"meaning|grammar|difference|usage|explain|translate|"
        r"\u610f\u5473|\u4f7f\u3044\u65b9|\u6587\u6cd5|\u9055\u3044|\u306a\u305c|\u6587\u5316)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        *,
        settings: Settings,
        database: Database,
        repository: WebSearchRepository,
    ) -> None:
        self.settings = settings
        self.database = database
        self.repository = repository

    async def resolve(
        self,
        *,
        user_id: int,
        text: str,
        local_references: Sequence[SearchResult],
    ) -> WebResearchDecision:
        normalized = text.strip()
        command = normalized.lower()
        if command in self._STATUS_COMMANDS:
            return WebResearchDecision(user_message=self.status_message())

        explicit_query = self._explicit_query(normalized)
        if explicit_query is not None:
            if not self.settings.web_search_is_configured:
                return WebResearchDecision(user_message=self._not_configured_message())
            query = explicit_query or self._consume_pending_query(user_id)
            if not query:
                return WebResearchDecision(
                    user_message=(
                        "\u6ca1\u6709\u7b49\u5f85\u786e\u8ba4\u7684\u8054\u7f51\u67e5\u8be2\u3002"
                        "\u8bf7\u53d1\u9001\uff1a\u8054\u7f51\u67e5 "
                        "<\u4f60\u8981\u67e5\u7684\u95ee\u9898>"
                    )
                )
            return await self._search(query)

        if local_references:
            return WebResearchDecision()
        if not self.settings.web_search_is_configured:
            return WebResearchDecision()
        if not self._KNOWLEDGE_PATTERN.search(normalized):
            return WebResearchDecision()
        if self.settings.web_search_mode == "always":
            return await self._search(normalized)

        self._set_pending_query(user_id, normalized)
        return WebResearchDecision(
            user_message=(
                "\u672c\u5730\u77e5\u8bc6\u5e93\u672a\u627e\u5230\u8db3\u591f\u76f8\u5173\u7684\u8d44\u6599\u3002\n"
                "\u5982\u9700\u8981\u8054\u7f51\u67e5\u8be2\u53ef\u4fe1\u6765\u6e90\uff0c\u8bf7\u56de\u590d\uff1a\u8054\u7f51\u67e5\n"
                "\u4e5f\u53ef\u4ee5\u76f4\u63a5\u53d1\u9001\uff1a\u8054\u7f51\u67e5 <\u95ee\u9898>"
            )
        )

    def status_message(self) -> str:
        if self.settings.web_search_is_configured:
            mode = (
                "\u6bcf\u6b21\u786e\u8ba4"
                if self.settings.web_search_mode == "ask"
                else "\u7b26\u5408\u6761\u4ef6\u65f6\u81ea\u52a8"
            )
            return (
                f"\u8054\u7f51\u68c0\u7d22\u5df2\u542f\u7528\u3002\u63d0\u4f9b\u65b9\uff1a{self.settings.web_search_provider}\u3002"
                f"\u68c0\u7d22\u6a21\u5f0f\uff1a{mode}\u3002"
            )
        return self._not_configured_message()

    def _not_configured_message(self) -> str:
        return (
            "\u8054\u7f51\u68c0\u7d22\u5c1a\u672a\u542f\u7528\u6216\u672a\u5b8c\u6210\u914d\u7f6e\u3002"
            "\u8bf7\u5728 .env \u4e2d\u542f\u7528 WEB_SEARCH_ENABLED\uff0c"
            "\u5e76\u914d\u7f6e Tavily API \u5bc6\u94a5。"
            "\u4e5f可以配置 SearXNG \u670d\u52a1\u5730\u5740\u3002"
        )

    @classmethod
    def _explicit_query(cls, text: str) -> str | None:
        normalized = text.strip()
        lower = normalized.lower()
        if lower in cls._CONFIRMATIONS:
            return ""
        for prefix in cls._QUERY_PREFIXES:
            if lower.startswith(prefix):
                return normalized[len(prefix) :].strip(" \u3000:\uff1a")
        return None

    async def _search(self, query: str) -> WebResearchDecision:
        try:
            candidates = await self._provider_search(query)
            trusted = [item for item in candidates if self._is_trusted_url(item.url)]
            if not trusted:
                return WebResearchDecision(
                    user_message=(
                        "\u5df2\u8054\u7f51\u67e5\u8be2\uff0c\u4f46\u672a\u627e\u5230\u7b26\u5408\u53ef\u4fe1\u6765\u6e90\u89c4\u5219\u7684\u8d44\u6599\u3002"
                        "\u53ef\u4ee5\u6362\u4e00\u4e2a\u66f4\u5177\u4f53\u7684\u5173\u952e\u8bcd\u6216\u6307\u5b9a\u7f51\u7ad9\u3002"
                    )
                )
            sources = await self._enrich_sources(trusted[: self.settings.web_search_max_results])
            if not sources:
                return WebResearchDecision(
                    user_message="\u8054\u7f51\u8d44\u6599\u8bfb\u53d6\u5931\u8d25\uff0c\u8bf7\u7a0d\u540e\u91cd\u8bd5\u6216\u66f4\u6362\u5173\u952e\u8bcd\u3002"
                )
            return WebResearchDecision(sources=tuple(sources))
        except WebSearchError as exc:
            logger.warning("web_search_failed", extra={"reason": str(exc)})
            return WebResearchDecision(
                user_message="\u8054\u7f51\u68c0\u7d22\u6682\u65f6\u4e0d\u53ef\u7528\uff0c\u8bf7\u7a0d\u540e\u91cd\u8bd5\u3002"
            )

    async def _provider_search(self, query: str) -> list[WebSource]:
        if self.settings.web_search_provider == "tavily":
            return await self._tavily_search(query)
        return await self._searxng_search(query)

    async def _tavily_search(self, query: str) -> list[WebSource]:
        if not self.settings.tavily_api_key:
            raise WebSearchError("Tavily API key is missing.")
        payload = {
            "api_key": self.settings.tavily_api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": self.settings.web_search_max_results * 3,
            "include_answer": False,
            "include_raw_content": "text",
        }
        async with httpx.AsyncClient(timeout=self.settings.web_search_timeout_seconds) as client:
            try:
                response = await client.post("https://api.tavily.com/search", json=payload)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise WebSearchError("Tavily request failed.") from exc
        return self._parse_search_results(response.json().get("results"))

    async def _searxng_search(self, query: str) -> list[WebSource]:
        base_url = (self.settings.searxng_base_url or "").rstrip("/")
        if not base_url:
            raise WebSearchError("SearXNG base URL is missing.")
        async with httpx.AsyncClient(timeout=self.settings.web_search_timeout_seconds) as client:
            try:
                response = await client.get(
                    f"{base_url}/search",
                    params={"q": query, "format": "json", "categories": "general"},
                )
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise WebSearchError("SearXNG request failed.") from exc
        return self._parse_search_results(response.json().get("results"))

    @staticmethod
    def _parse_search_results(raw_results: object) -> list[WebSource]:
        if not isinstance(raw_results, list):
            return []
        items: list[WebSource] = []
        for raw in raw_results:
            if not isinstance(raw, dict):
                continue
            url = str(raw.get("url") or "").strip()
            title = unescape(str(raw.get("title") or "")).strip()
            text = unescape(str(raw.get("raw_content") or raw.get("content") or "")).strip()
            host = (urlsplit(url).hostname or "").lower()
            if url and title and host:
                items.append(WebSource(source_name=title[:240], url=url, text=text, host=host))
        return items

    async def _enrich_sources(self, sources: Sequence[WebSource]) -> list[WebSource]:
        enriched: list[WebSource] = []
        for source in sources:
            text = source.text[: self.settings.web_page_max_chars].strip()
            if len(text) < 160:
                fetched = await self._fetch_page_text(source.url)
                if fetched:
                    text = fetched
            if text:
                enriched.append(
                    WebSource(
                        source_name=source.source_name,
                        url=source.url,
                        text=text[: self.settings.web_page_max_chars],
                        host=source.host,
                    )
                )
        return enriched

    async def _fetch_page_text(self, url: str) -> str:
        current_url = url
        async with httpx.AsyncClient(
            timeout=self.settings.web_search_timeout_seconds,
            follow_redirects=False,
            headers={"User-Agent": "PersonalLanguageTutorAgent/0.7 (+local study use)"},
        ) as client:
            response: httpx.Response | None = None
            for _ in range(4):
                if not await self._is_safe_public_url(current_url):
                    return ""
                try:
                    response = await client.get(current_url)
                except httpx.HTTPError:
                    return ""
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        return ""
                    current_url = urljoin(current_url, location)
                    continue
                try:
                    response.raise_for_status()
                except httpx.HTTPError:
                    return ""
                break
            else:
                return ""

        if response is None:
            return ""
        content_type = response.headers.get("content-type", "").lower()
        if not ("text/html" in content_type or "text/plain" in content_type):
            return ""
        if len(response.content) > self.settings.web_page_max_chars * 12:
            return ""
        if "text/plain" in content_type:
            return re.sub(r"\s+", " ", response.text).strip()[: self.settings.web_page_max_chars]
        parser = _TextExtractor()
        try:
            parser.feed(response.text)
        except Exception:
            return ""
        return parser.text()[: self.settings.web_page_max_chars]

    def _is_trusted_url(self, url: str) -> bool:
        host = (urlsplit(url).hostname or "").lower()
        return any(
            host == domain or host.endswith("." + domain)
            for domain in self.settings.trusted_web_domains
        )

    async def _is_safe_public_url(self, url: str) -> bool:
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            return False
        try:
            addresses = await asyncio.to_thread(socket.getaddrinfo, parts.hostname, None)
        except OSError:
            return False
        for family, _, _, _, sockaddr in addresses:
            if family not in {socket.AF_INET, socket.AF_INET6}:
                return False
            address = ipaddress.ip_address(sockaddr[0])
            if not address.is_global:
                return False
        return bool(addresses)

    def _set_pending_query(self, user_id: int, query: str) -> None:
        with self.database.session() as session:
            self.repository.set_pending(session, user_id=user_id, query=query)

    def _consume_pending_query(self, user_id: int) -> str | None:
        with self.database.session() as session:
            return self.repository.consume_pending(session, user_id=user_id)
