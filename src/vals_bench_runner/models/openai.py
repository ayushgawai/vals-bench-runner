"""OpenAI provider implementation."""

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


class OpenAIProvider(BaseModelProvider):
    """OpenAI API provider."""

    provider_type = ProviderType.OPENAI
    provider_name = "OpenAI"

    def __init__(self, api_key: Optional[str] = None, **kwargs):
        super().__init__(api_key, **kwargs)
        self._client = None

    def _env_key(self) -> str:
        return "OPENAI_API_KEY"

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def generate(self, request: ModelRequest) -> ModelResponse:
        model_id = request.model or "gpt-4o-mini"
        start = time.perf_counter()
        client = self._get_client()

        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            stop=request.stop_sequences or None,
        )

        latency_ms = (time.perf_counter() - start) * 1000
        choice = response.choices[0]
        usage = {}
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
        return ModelResponse(
            content=choice.message.content or "",
            model_id=model_id,
            usage=usage,
            finish_reason=choice.finish_reason,
            latency_ms=latency_ms,
        )

    def count_tokens(self, text: str) -> int:
        try:
            import tiktoken
            enc = tiktoken.encoding_for_model("gpt-4o-mini")
            return len(enc.encode(text))
        except ImportError:
            return len(text) // 4
