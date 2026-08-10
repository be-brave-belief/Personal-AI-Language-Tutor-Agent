from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    """Raised when a local Ollama server cannot satisfy a request."""


@dataclass(frozen=True)
class OllamaStatus:
    available: bool
    model_available: bool
    detail: str | None = None


class OllamaClient:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        embedding_model: str = "nomic-embed-text",
        timeout_seconds: float,
        think: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embedding_model = embedding_model
        self.timeout_seconds = timeout_seconds
        self.think = think

    async def status(self, *, model: str | None = None) -> OllamaStatus:
        requested_model = model or self.model
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
            names = {str(item.get("name")) for item in response.json().get("models", [])}
            model_available = requested_model in names or f"{requested_model}:latest" in names
            return OllamaStatus(
                available=True,
                model_available=model_available,
                detail=None if model_available else f"Model '{requested_model}' is not installed.",
            )
        except httpx.HTTPError as exc:
            return OllamaStatus(available=False, model_available=False, detail=str(exc))

    async def chat(self, messages: list[dict[str, object]]) -> str:
        response = await self._post(
            "/api/chat",
            {"model": self.model, "messages": messages, "stream": False},
        )
        return self._chat_content(response)

    async def chat_json(
        self, messages: list[dict[str, object]], schema: dict[str, object]
    ) -> dict[str, object]:
        response = await self._post(
            "/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": schema,
                "think": self.think,
            },
        )
        content = self._chat_content(response)
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise OllamaError("Ollama did not return valid JSON for the structured task.") from exc
        if not isinstance(parsed, dict):
            raise OllamaError("Ollama returned a JSON value instead of a JSON object.")
        return parsed

    async def chat_json_with_image(
        self,
        messages: list[dict[str, object]],
        image_bytes: bytes,
        schema: dict[str, object],
        *,
        model: str,
    ) -> dict[str, object]:
        """Run a structured local vision request without persisting the image."""
        if not image_bytes:
            raise OllamaError("The image payload is empty.")
        image_message = (
            dict(messages[-1])
            if messages
            else {"role": "user", "content": "Analyze image."}
        )
        image_message["images"] = [base64.b64encode(image_bytes).decode("ascii")]
        request_messages = [*messages[:-1], image_message]
        response = await self._post(
            "/api/chat",
            {
                "model": model,
                "messages": request_messages,
                "stream": False,
                "format": schema,
                "think": False,
            },
        )
        content = self._chat_content(response)
        if content.startswith("```"):
            content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise OllamaError("Ollama did not return valid JSON for the visual task.") from exc
        if not isinstance(parsed, dict):
            raise OllamaError("Ollama returned a JSON value instead of a JSON object.")
        return parsed

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = await self._post(
            "/api/embed",
            {"model": self.embedding_model, "input": texts},
        )
        embeddings = response.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise OllamaError("Ollama returned invalid embeddings.")
        try:
            return [[float(value) for value in embedding] for embedding in embeddings]
        except (TypeError, ValueError) as exc:
            raise OllamaError("Ollama returned non-numeric embeddings.") from exc

    async def _post(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(f"{self.base_url}{path}", json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPError as exc:
            logger.warning("ollama_request_failed", exc_info=exc)
            raise OllamaError("Ollama is unavailable or the model request failed.") from exc
        if not isinstance(data, dict):
            raise OllamaError("Ollama returned invalid JSON.")
        return data

    @staticmethod
    def _chat_content(response: dict[str, object]) -> str:
        message = response.get("message")
        content = message.get("content", "").strip() if isinstance(message, dict) else ""
        if not isinstance(content, str) or not content:
            raise OllamaError("Ollama returned an empty chat response.")
        return content
