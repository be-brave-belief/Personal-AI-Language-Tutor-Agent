from tutor_agent.rag.vector_store import SearchResult
from tutor_agent.schemas import IncomingMessage
from tutor_agent.services.tutor import TutorService


class FakeRetriever:
    async def retrieve(self, query: str):
        return [
            SearchResult(
                text="The course explains that te iru can express ongoing action.",
                source_name="grammar-notes.md",
                location="Section 2",
                score=0.91,
            )
        ]


async def test_tutor_adds_retrieved_context_and_source_label(database, repository, fake_ollama):
    tutor = TutorService(
        database=database,
        repository=repository,
        ollama=fake_ollama,
        history_turns=2,
        retriever=FakeRetriever(),
    )
    incoming = IncomingMessage(
        event_id="rag-event",
        message_id="rag-message",
        open_id="ou_rag",
        chat_id="oc_rag",
        chat_type="p2p",
        message_type="text",
        text="Explain te iru",
    )

    reply = await tutor.respond(incoming)

    assert reply is not None
    assert "\u672c\u5730\u53c2\u8003\u8d44\u6599\uff1a" in reply.content
    assert "grammar-notes.md (Section 2)" in reply.content
    assert any(
        "Local study-material excerpts" in message["content"] for message in fake_ollama.requests[0]
    )


class SourceEmittingOllama:
    model = "fake-model"

    async def chat(self, messages):
        return "Answer text.\n\nSources:\n- unrelated.pdf (Page 99)"


async def test_model_sources_are_removed_and_application_adds_only_retrieved_sources(
    database, repository
):
    tutor = TutorService(
        database=database,
        repository=repository,
        ollama=SourceEmittingOllama(),
        history_turns=2,
        retriever=FakeRetriever(),
    )
    incoming = IncomingMessage(
        event_id="source-clean-event",
        message_id="source-clean-message",
        open_id="ou_source_clean",
        chat_id="oc_source_clean",
        chat_type="p2p",
        message_type="text",
        text="Explain te iru",
    )

    reply = await tutor.respond(incoming)

    assert reply is not None
    assert "unrelated.pdf" not in reply.content
    assert reply.content.count("\u672c\u5730\u53c2\u8003\u8d44\u6599\uff1a") == 1
    assert "grammar-notes.md (Section 2)" in reply.content


class FakeWebResearch:
    async def resolve(self, *, user_id, text, local_references):
        from tutor_agent.services.web_research import WebResearchDecision, WebSource

        return WebResearchDecision(
            sources=(
                WebSource(
                    source_name="\u53ef\u4fe1\u65e5\u8bed\u8d44\u6599",
                    url="https://www.jpf.go.jp/example",
                    text="\u3066\u3044\u308b\u306e\u89e3\u8aac\u3067\u3059\u3002",
                    host="www.jpf.go.jp",
                ),
            )
        )


async def test_tutor_adds_web_context_and_only_web_citations(database, repository, fake_ollama):
    tutor = TutorService(
        database=database,
        repository=repository,
        ollama=fake_ollama,
        history_turns=2,
        web_research_handler=FakeWebResearch(),
    )
    incoming = IncomingMessage(
        event_id="web-event",
        message_id="web-message",
        open_id="ou_web_tutor",
        chat_id="oc_web_tutor",
        chat_type="p2p",
        message_type="text",
        text="\u8054\u7f51\u67e5 \u3066\u3044\u308b",
    )

    reply = await tutor.respond(incoming)

    assert reply is not None
    assert "\u8054\u7f51\u53c2\u8003\u8d44\u6599\uff1a" in reply.content
    assert "www.jpf.go.jp" in reply.content
    assert "\u672c\u5730\u53c2\u8003\u8d44\u6599" not in reply.content
    assert any("Trusted web excerpts" in item["content"] for item in fake_ollama.requests[0])
