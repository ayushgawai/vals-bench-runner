"""Model provider registry."""

from typing import Optional

from vals_bench_runner.models.base import BaseModelProvider, ModelRequest, ModelResponse, ProviderType
from vals_bench_runner.models.openai import OpenAIProvider
from vals_bench_runner.models.anthropic import AnthropicProvider
from vals_bench_runner.models.gemini import GeminiProvider


class MockProvider(BaseModelProvider):
    """Mock provider for testing without API keys."""

    provider_type = ProviderType.LOCAL
    provider_name = "Mock"

    def __init__(self, api_key: Optional[str] = None, **kwargs):
        super().__init__(api_key=api_key, **kwargs)
        self.responses = kwargs.get("responses", {})
        self.default_response = kwargs.get("default_response", "Mock response.")

    def _env_key(self) -> str:
        return "MOCK_API_KEY"

    def generate(self, request: ModelRequest) -> ModelResponse:
        import time
        model_id = request.model or "mock-v1"
        prompt = request.messages[-1].content if request.messages else ""
        content = self.responses.get(prompt, self.default_response)
        latency = 10 + len(prompt) * 0.01
        return ModelResponse(
            content=content,
            model_id=model_id,
            usage={"prompt_tokens": len(prompt) // 4, "completion_tokens": len(content) // 4},
            latency_ms=latency,
        )

    def count_tokens(self, text: str) -> int:
        return len(text) // 4


class ModelRegistry:
    """Registry of model providers."""

    PROVIDERS = {
        "openai": OpenAIProvider,
        "anthropic": AnthropicProvider,
        "gemini": GeminiProvider,
        "mock": MockProvider,
    }

    def __init__(self):
        self._models: dict = {}

    def register(self, model_id: str, provider: str, **kwargs):
        """Register a model with a given provider."""
        provider_cls = self.PROVIDERS.get(provider)
        if not provider_cls:
            raise ValueError(f"Unknown provider: {provider}. Available: {list(self.PROVIDERS.keys())}")
        instance = provider_cls(**kwargs)
        self._models[model_id] = {
            "id": model_id,
            "provider": provider,
            "provider_name": instance.provider_name,
            "type": instance.model_type,
            "instance": instance,
        }

    def get(self, model_id: str) -> BaseModelProvider:
        """Get a model provider instance."""
        if model_id not in self._models:
            # Auto-register from environment
            if model_id.startswith("gpt"):
                self.register(model_id, "openai")
            elif model_id.startswith("claude"):
                self.register(model_id, "anthropic")
            elif model_id.startswith("gemini"):
                self.register(model_id, "gemini")
            else:
                self.register(model_id, "mock")
        return self._models[model_id]["instance"]

    def get_info(self, model_id: str) -> dict:
        """Get model metadata."""
        if model_id not in self._models:
            self.get(model_id)
        entry = self._models[model_id]
        return {
            "id": entry["id"],
            "provider": entry["provider"],
            "provider_name": entry["provider_name"],
            "type": entry["type"],
        }

    def list(self) -> list[str]:
        """List all registered model IDs."""
        if not self._models:
            # Pre-populate with defaults
            self.register("mock-v1", "mock")
            self.register("mock-v2", "mock")
        return list(self._models.keys())
