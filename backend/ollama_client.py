"""Async HTTP client for local Ollama (/api/tags, /api/chat, /api/embed)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or returns an invalid response."""


class OllamaClient:
    """Thin async wrapper around Ollama's local REST API with VRAM controls."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._timeout = httpx.Timeout(timeout, connect=5.0)

    def set_base_url(self, base_url: str) -> None:
        """Update the loopback base URL used for subsequent requests."""
        self.base_url = base_url.rstrip("/")

    async def list_models(self) -> list[dict[str, Any]]:
        """Return installed models from GET /api/tags."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=3.0), trust_env=False) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                payload = response.json()
                return list(payload.get("models", []))
        except httpx.HTTPError as exc:
            raise OllamaError(f"Cannot reach Ollama at {self.base_url}: {exc}") from exc

    async def check_health(self) -> dict[str, Any]:
        """Return connectivity status and list of installed model names."""
        try:
            models = await self.list_models()
            names = [m.get("name", "") for m in models if m.get("name")]
            return {"ok": True, "url": self.base_url, "models": names}
        except OllamaError as exc:
            return {"ok": False, "url": self.base_url, "models": [], "error": str(exc)}

    async def embed(
        self,
        model: str,
        inputs: str | list[str],
        *,
        num_gpu: int = 0,
        keep_alive: str | int = "5m",
    ) -> list[list[float]]:
        """Compute embeddings via POST /api/embed (CPU by default via num_gpu=0)."""
        payload: dict[str, Any] = {
            "model": model,
            "input": inputs,
            "options": {"num_gpu": num_gpu},
            "keep_alive": keep_alive,
        }
        try:
            async with httpx.AsyncClient(timeout=self._timeout, trust_env=False) as client:
                response = await client.post(f"{self.base_url}/api/embed", json=payload)
                response.raise_for_status()
                data = response.json()
                embeddings = data.get("embeddings")
                if embeddings is None:
                    raise OllamaError("Ollama /api/embed returned no embeddings field.")
                return [[float(x) for x in vec] for vec in embeddings]
        except httpx.HTTPError as exc:
            raise OllamaError(f"Embedding request failed for '{model}': {exc}") from exc

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        num_ctx: int = 4096,
        num_gpu: int | None = None,
        keep_alive: str | int = "5m",
        fmt: str | dict[str, Any] | None = None,
        temperature: float = 0.2,
        think: bool | None = None,
        num_predict: int | None = None,
    ) -> dict[str, Any]:
        """Send a non-streaming chat completion to POST /api/chat."""
        options: dict[str, Any] = {"num_ctx": num_ctx, "temperature": temperature}
        if num_gpu is not None:
            options["num_gpu"] = num_gpu
        if num_predict is not None:
            options["num_predict"] = num_predict

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
            "keep_alive": keep_alive,
        }
        if fmt:
            payload["format"] = fmt
        if think is not None:
            payload["think"] = think

        try:
            async with httpx.AsyncClient(timeout=self._timeout, trust_env=False) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                return dict(response.json())
        except httpx.HTTPError as exc:
            raise OllamaError(f"Chat request failed for '{model}': {exc}") from exc

    async def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        num_ctx: int = 4096,
        num_gpu: int | None = None,
        keep_alive: str | int = "5m",
        temperature: float = 0.2,
        think: bool | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream NDJSON chat chunks from POST /api/chat."""
        options: dict[str, Any] = {"num_ctx": num_ctx, "temperature": temperature}
        if num_gpu is not None:
            options["num_gpu"] = num_gpu

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": options,
            "keep_alive": keep_alive,
        }
        if think is not None:
            payload["think"] = think
        try:
            async with httpx.AsyncClient(timeout=self._timeout, trust_env=False) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/api/chat", json=payload
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        yield json.loads(line)
        except httpx.HTTPError as exc:
            raise OllamaError(f"Streaming chat failed for '{model}': {exc}") from exc

    async def unload_model(self, model: str) -> None:
        """Immediately evict a model from GPU VRAM using keep_alive=0."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": [],
            "stream": False,
            "keep_alive": 0,
        }
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=3.0), trust_env=False) as client:
                await client.post(f"{self.base_url}/api/chat", json=payload)
        except httpx.HTTPError:
            # Unload is best-effort so swapping proceeds even if model was already evicted.
            return
