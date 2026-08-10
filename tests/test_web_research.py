import httpx

from tutor_agent.config import Settings
from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.repositories import TutorRepository, WebSearchRepository
from tutor_agent.services.web_research import WebResearchDecision, WebResearchService, WebSource


class FakeWebResearchService(WebResearchService):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.queries: list[str] = []

    async def _search(self, query: str) -> WebResearchDecision:
        self.queries.append(query)
        return WebResearchDecision(
            sources=(
                WebSource(
                    source_name="\u65e5\u8bed\u6559\u80b2\u8d44\u6599",
                    url="https://www.jpf.go.jp/example",
                    text="\u3066\u3044\u308b\u306e\u4f7f\u3044\u65b9\u306b\u95a2\u3059\u308b\u89e3\u8aac\u3067\u3059\u3002",
                    host="www.jpf.go.jp",
                ),
            )
        )


def settings():
    return Settings(
        WEB_SEARCH_ENABLED=True,
        WEB_SEARCH_PROVIDER="tavily",
        TAVILY_API_KEY="test-key",
        WEB_SEARCH_MODE="ask",
    )


def create_user(database):
    with database.session() as session:
        return TutorRepository().get_or_create_user(session, open_id="ou_web").id


async def test_rag_miss_requests_consent_then_uses_the_saved_query(database):
    user_id = create_user(database)
    service = FakeWebResearchService(
        settings=settings(),
        database=database,
        repository=WebSearchRepository(),
    )

    offered = await service.resolve(
        user_id=user_id,
        text="\u3066\u3044\u308b\u306e\u4f7f\u3044\u65b9\u3092\u8aac\u660e\u3057\u3066",
        local_references=[],
    )
    accepted = await service.resolve(
        user_id=user_id,
        text="\u8054\u7f51\u67e5",
        local_references=[],
    )

    assert offered.user_message is not None
    assert "\u8054\u7f51\u67e5" in offered.user_message
    expected_query = "\u3066\u3044\u308b\u306e\u4f7f\u3044\u65b9\u3092\u8aac\u660e\u3057\u3066"
    assert service.queries == [expected_query]
    assert accepted.sources[0].host == "www.jpf.go.jp"


async def test_local_rag_result_has_priority_over_web_search(database):
    user_id = create_user(database)
    service = FakeWebResearchService(
        settings=settings(),
        database=database,
        repository=WebSearchRepository(),
    )
    local = [
        SearchResult(
            text="\u672c\u5730\u6559\u6750\u89e3\u8bf4",
            source_name="grammar.pdf",
            location="Page 8",
            score=0.9,
        )
    ]

    decision = await service.resolve(
        user_id=user_id,
        text="\u3066\u3044\u308b\u306e\u4f7f\u3044\u65b9",
        local_references=local,
    )

    assert decision.user_message is None
    assert not decision.sources
    assert not service.queries


async def test_explicit_web_query_bypasses_consent(database):
    user_id = create_user(database)
    service = FakeWebResearchService(
        settings=settings(),
        database=database,
        repository=WebSearchRepository(),
    )

    decision = await service.resolve(
        user_id=user_id,
        text="\u8054\u7f51\u67e5 \u65e5\u8bed \u3066\u3044\u308b \u4f7f\u3044\u65b9",
        local_references=[],
    )

    assert decision.user_message is None
    assert service.queries == ["\u65e5\u8bed \u3066\u3044\u308b \u4f7f\u3044\u65b9"]


def test_only_configured_trusted_domains_are_accepted(database):
    service = FakeWebResearchService(
        settings=settings(),
        database=database,
        repository=WebSearchRepository(),
    )

    assert service._is_trusted_url("https://www.jpf.go.jp/page") is True
    assert service._is_trusted_url("https://example.org/page") is False


async def test_tavily_provider_sends_query_and_parses_results(monkeypatch, database):
    service = WebResearchService(
        settings=settings(),
        database=database,
        repository=WebSearchRepository(),
    )
    captured = {}

    async def fake_post(self, url, json):
        captured["url"] = url
        captured["payload"] = json
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=request,
            json={
                "results": [
                    {
                        "title": "\u65e5\u672c\u56fd\u9645\u4ea4\u6d41\u57fa\u91d1",
                        "url": "https://www.jpf.go.jp/example",
                        "content": "\u65e5\u8bed\u5b66\u4e60\u8d44\u6599",
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    results = await service._tavily_search("\u65e5\u8bed \u3066\u3044\u308b")

    assert captured["url"] == "https://api.tavily.com/search"
    assert captured["payload"]["query"] == "\u65e5\u8bed \u3066\u3044\u308b"
    assert results[0].host == "www.jpf.go.jp"
