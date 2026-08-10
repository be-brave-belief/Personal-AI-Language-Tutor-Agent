import httpx

from tutor_agent.services.ollama import OllamaClient, OllamaError


async def test_status_reports_available_model(monkeypatch):
    async def fake_get(self, url):
        request = httpx.Request("GET", url)
        return httpx.Response(
            200,
            request=request,
            json={"models": [{"name": "qwen3:4b"}, {"name": "nomic-embed-text:latest"}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    client = OllamaClient(base_url="http://test", model="qwen3:4b", timeout_seconds=1)
    status = await client.status()
    assert status.available is True
    assert status.model_available is True


async def test_chat_raises_when_server_fails(monkeypatch):
    async def fake_post(self, url, json):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    client = OllamaClient(base_url="http://test", model="qwen3:4b", timeout_seconds=1)
    try:
        await client.chat([{"role": "user", "content": "hi"}])
    except OllamaError:
        pass
    else:
        raise AssertionError("Expected OllamaError")


async def test_status_treats_latest_tag_as_the_default_model(monkeypatch):
    async def fake_get(self, url):
        request = httpx.Request("GET", url)
        return httpx.Response(
            200, request=request, json={"models": [{"name": "nomic-embed-text:latest"}]}
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    client = OllamaClient(base_url="http://test", model="qwen3:4b", timeout_seconds=1)

    status = await client.status(model="nomic-embed-text")

    assert status.available is True
    assert status.model_available is True


async def test_visual_json_request_sends_base64_image_and_disables_thinking(monkeypatch):
    captured = {}

    async def fake_post(self, url, json):
        captured["url"] = url
        captured["payload"] = json
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            request=request,
            json={"message": {"content": '{"ocr_text":"ok"}'}},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    client = OllamaClient(
        base_url="http://test",
        model="qwen3:4b",
        timeout_seconds=1,
        think=True,
    )

    result = await client.chat_json_with_image(
        [{"role": "user", "content": "read this"}],
        b"image-bytes",
        {"type": "object"},
        model="vision-model",
    )

    assert result == {"ocr_text": "ok"}
    assert captured["payload"]["model"] == "vision-model"
    assert captured["payload"]["think"] is False
    assert captured["payload"]["messages"][-1]["images"] == ["aW1hZ2UtYnl0ZXM="]
