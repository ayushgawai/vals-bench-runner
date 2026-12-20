"""Base model interface and provider registry."""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ProviderType(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    LOCAL = "local"


@dataclass
class Message:
    """A single message in a conversation."""
    role: str  # "system", "user", "assistant"
    content: str


@dataclass
class ModelRequest:
    """Request to a language model."""
    messages: list[Message]
    max_tokens: int = 1024
    temperature: float = 0.7
    stop_sequences: list[str] = field(default_factory=list)
    model: Optional[str] = None


@dataclass
class ModelResponse:
    """Response from a language model."""
    content: str
    model_id: str
    usage: dict = field(default_factory=dict)
    finish_reason: str = "stop"
    latency_ms: float = 0.0
    metadata: dict = field(default_factory=dict)


class BaseModelProvider(ABC):
    """Abstract base class for model providers."""

    provider_type: ProviderType
    provider_name: str
    model_type: str = "chat"

    def __init__(self, api_key: Optional[str] = None, **kwargs):
        self.api_key = api_key or os.environ.get(self._env_key(), "")
        self.config = kwargs

    @abstractmethod
    def _env_key(self) -> str:
        """Return the environment variable name for the API key."""
        ...

    @abstractmethod
    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response for the given request."""
        ...

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in the given text."""
        ...

    async def generate_async(self, request: ModelRequest) -> ModelResponse:
        """Async version — defaults to sync wrapper."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.generate, request)
