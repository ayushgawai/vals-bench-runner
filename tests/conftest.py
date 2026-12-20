"""Shared pytest fixtures."""

import pytest


@pytest.fixture
def sample_bench_config():
    """Return a minimal benchmark config dict."""
    return {
        "name": "sample",
        "version": "1.0.0",
        "description": "Sample benchmark",
        "tasks": [
            {
                "id": "s1",
                "prompt": "What is 2+2?",
                "expected": "4",
                "category": "math",
                "difficulty": "easy",
            }
        ],
        "metrics": ["token_f1"],
        "threshold": 0.5,
    }
