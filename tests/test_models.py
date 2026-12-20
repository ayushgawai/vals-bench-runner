"""Tests for model providers."""

import pytest

from vals_bench_runner.models.base import Message, ModelRequest, ModelResponse
from vals_bench_runner.models.registry import ModelRegistry, MockProvider


class TestMockProvider:
    def test_generate_default(self):
        provider = MockProvider()
        req = ModelRequest(messages=[Message(role="user", content="test")])
        resp = provider.generate(req)
        assert resp.content == "Mock response."
        assert resp.model_id == "mock-v1"
        assert resp.latency_ms > 0

    def test_generate_custom_response(self):
        provider = MockProvider(responses={"hello": "Hi there!"})
        req = ModelRequest(messages=[Message(role="user", content="hello")])
        resp = provider.generate(req)
        assert resp.content == "Hi there!"

    def test_count_tokens(self):
        provider = MockProvider()
        count = provider.count_tokens("hello world")
        assert count > 0


class TestModelRegistry:
    def test_register_and_get(self):
        registry = ModelRegistry()
        registry.register("test-model", "mock")
        info = registry.get_info("test-model")
        assert info["provider"] == "mock"
        assert info["provider_name"] == "Mock"

    def test_auto_register_openai(self):
        registry = ModelRegistry()
        info = registry.get_info("gpt-4o")
        assert info["provider"] == "openai"

    def test_auto_register_anthropic(self):
        registry = ModelRegistry()
        info = registry.get_info("claude-3-5-sonnet")
        assert info["provider"] == "anthropic"

    def test_auto_register_gemini(self):
        registry = ModelRegistry()
        info = registry.get_info("gemini-pro")
        assert info["provider"] == "gemini"

    def test_unknown_model_falls_back_to_mock(self):
        registry = ModelRegistry()
        info = registry.get_info("some-unknown-model")
        assert info["provider"] == "mock"

    def test_list(self):
        registry = ModelRegistry()
        ids = registry.list()
        assert len(ids) > 0


class TestModelProviderInterface:
    def test_request_dataclass(self):
        req = ModelRequest(
            messages=[Message(role="user", content="hello")],
            max_tokens=100,
            temperature=0.5,
        )
        assert req.max_tokens == 100
        assert len(req.messages) == 1

    def test_response_dataclass(self):
        resp = ModelResponse(
            content="test",
            model_id="test",
            usage={"total_tokens": 10},
            latency_ms=50.0,
        )
        assert resp.content == "test"
        assert resp.usage["total_tokens"] == 10
