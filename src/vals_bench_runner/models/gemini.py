"""Google Gemini provider implementation."""

import os
import time
from typing import Optional

from vals_bench_runner.models.base import (
    BaseModelProvider,
    Message,
    ModelRequest,
    ModelResponse,
    ProviderType,
)


class GeminiProvider(BaseModelProvider):
    """Google Gemini API provider."""

    provider_type = ProviderType.GEMINI
    provider_name = "Google"

    def __init__(self, api_key: Optional[str] = None, **kwargs):
        super().__init__(api_key, **kwargs)
        self._client = None

    def _env_key(self) -> str:
        return "GOOGLE_API_KEY"

    def _get_client(self):
        if self._client is None:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._client = genai.GenerativeModel(
                    self.config.get("model", "gemini-2.0-flash")
                )
            except ImportError:
                raise ImportError(
                    "google-generativeai required. Install: pip install google-generativeai"
                )
        return self._client

    def generate(self, request: ModelRequest) -> ModelResponse:
        model_id = request.model or "gemini-2.0-flash"
        start = time.perf_counter()
        client = self._get_client()

        history = []
        for m in request.messages:
            history.append({"role": m.role, "parts": [m.content]})

        response = client.generate_content(
            contents=history,
            generation_config={
                "max_output_tokens": request.max_tokens,
                "temperature": request.temperature,
                "stop_sequences": request.stop_sequences or None,
            },
        )

        latency_ms = (time.perf_counter() - start) * 1000
        content = response.text if response.candidates else ""
        usage = {}
        if hasattr(response, "usage_metadata"):
            um = response.usage_metadata
            usage = {
                "prompt_tokens": um.prompt_token_count,
                "completion_tokens": um.candidates_token_count,
                "total_tokens": um.total_token_count,
            }
        return ModelResponse(
            content=content,
            model_id=model_id,
            usage=usage,
            finish_reason="stop",
            latency_ms=latency_ms,
        )

    def count_tokens(self, text: str) -> int:
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            model = genai.GenerativeModel(self.config.get("model", "gemini-2.0-flash"))
            result = model.count_tokens(text)
            return result.total_tokens
        except Exception:
            return len(text) // 4
