"""Anthropic Claude provider implementation."""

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


class AnthropicProvider(BaseModelProvider):
    """Anthropic Claude API provider."""

    provider_type = ProviderType.ANTHROPIC
    provider_name = "Anthropic"

    def __init__(self, api_key: Optional[str] = None, **kwargs):
        super().__init__(api_key, **kwargs)
        self._client = None

    def _env_key(self) -> str:
        return "ANTHROPIC_API_KEY"

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                raise ImportError(
                    "anthropic package required. Install: pip install anthropic"
                )
        return self._client

    def generate(self, request: ModelRequest) -> ModelResponse:
        model_id = request.model or "claude-sonnet-4-5"
        start = time.perf_counter()
        client = self._get_client()

        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        system_msg = None
        if messages and messages[0]["role"] == "system":
            system_msg = messages.pop(0)["content"]

        response = client.messages.create(
            model=model_id,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            system=system_msg,
            messages=messages,
        )

        latency_ms = (time.perf_counter() - start) * 1000
        usage = {}
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
            }
        return ModelResponse(
            content=response.content[0].text if response.content else "",
            model_id=model_id,
            usage=usage,
            finish_reason=response.stop_reason or "stop",
            latency_ms=latency_ms,
        )

    def count_tokens(self, text: str) -> int:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self.api_key)
            count = client.messages.count_tokens(
                model=self.config.get("model", "claude-sonnet-4-5"),
                messages=[{"role": "user", "content": text}],
            )
            return count.input_tokens
        except Exception:
            return len(text) // 4
