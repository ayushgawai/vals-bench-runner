"""Benchmark configuration model."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BenchmarkTask:
    """A single evaluation task."""
    id: str
    prompt: str
    expected: Any = None
    category: str = "general"
    difficulty: str = "medium"
    metadata: dict = field(default_factory=dict)


@dataclass
class BenchmarkConfig:
    """Full benchmark configuration."""
    name: str
    version: str
    description: str
    tasks: list[BenchmarkTask]
    metrics: list[str] = field(default_factory=lambda: ["token_f1"])
    threshold: float = 0.5
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "BenchmarkConfig":
        tasks = [BenchmarkTask(**t) for t in data.get("tasks", [])]
        return cls(
            name=data["name"],
            version=data.get("version", "1.0.0"),
            description=data.get("description", ""),
            tasks=tasks,
            metrics=data.get("metrics", ["token_f1"]),
            threshold=data.get("threshold", 0.5),
            metadata=data.get("metadata", {}),
        )
