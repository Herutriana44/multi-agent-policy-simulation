from __future__ import annotations

import json
from typing import Any

from google import genai
from google.genai import types

import config
from services.rate_limiter import QuotaExceededError, get_limiter


class GeminiClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        limiter=None,
    ) -> None:
        key = api_key or config.GEMINI_API_KEY
        if not key:
            raise ValueError("GEMINI_API_KEY is not set")
        self._client = genai.Client(api_key=key)
        self._model = model or config.GEMINI_MODEL
        self._limiter = limiter or get_limiter()

    @property
    def model(self) -> str:
        return self._model

    def generate_json(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.4,
        max_output_tokens: int = 8192,
        acquire_reason: str = "",
    ) -> tuple[dict[str, Any] | list[Any], str]:
        """Returns (parsed_json, raw_text)."""
        m = model or self._model
        self._limiter.acquire(reason=acquire_reason or f"generate_json:{m}")
        response = self._client.models.generate_content(
            model=m,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                response_mime_type="application/json",
            ),
        )

        raw = (response.text or "").strip()
        if not raw:
            raise ValueError("Empty response from Gemini")
        try:
            parsed: Any = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON from model: {e}\n---\n{raw[:2000]}") from e
        if not isinstance(parsed, (dict, list)):
            raise TypeError("Expected JSON object or array")
        self._limiter.record_successful_request()
        return parsed, raw

    def generate_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.4,
        max_output_tokens: int = 2048,
        acquire_reason: str = "",
    ) -> str:
        m = model or self._model
        self._limiter.acquire(reason=acquire_reason or f"generate_text:{m}")
        response = self._client.models.generate_content(
            model=m,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            ),
        )
        text = (response.text or "").strip()
        self._limiter.record_successful_request()
        return text


__all__ = ["GeminiClient", "QuotaExceededError"]
