"""OpenAI-compatible LLM client used by the example agents."""
from __future__ import annotations

from typing import Any

import httpx

from .config import settings


class DeepSeekClient:
    """Small async client for DeepSeek's chat completions endpoint."""

    def __init__(self, api_key: str, base_url: str, model: str, timeout: float = 120.0):
        if not api_key:
            raise ValueError("LLM_API_KEY is required to use DeepSeek-backed agents")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.last_usage: dict[str, int] = {}

    @classmethod
    def from_settings(cls) -> "DeepSeekClient":
        return cls(settings.llm_api_key, settings.llm_base_url, settings.llm_model)

    async def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> str:
        """Return the assistant text from a chat completion."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
        if response.is_error:
            raise RuntimeError(
                f"DeepSeek API request failed ({response.status_code}): {response.text[:500]}"
            )
        body: dict[str, Any] = response.json()
        self.last_usage = body.get("usage", {})
        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("DeepSeek API returned an invalid completion response") from exc