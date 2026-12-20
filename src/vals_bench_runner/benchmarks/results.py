"""Benchmark task and result models."""

from dataclasses import dataclass, field
from typing import Any

from vals_bench_runner.scoring.scorers import ScoreResult


@dataclass
class TaskResult:
    """Result for a single task."""
    task_id: str
    model_id: str
    output: str
    scores: list[ScoreResult]
    passed: bool
    latency_ms: float
    usage: dict
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "model_id": self.model_id,
            "output": self.output,
            "scores": [s.to_dict() for s in self.scores],
            "passed": self.passed,
            "latency_ms": self.latency_ms,
            "usage": self.usage,
            "error": self.error,
        }


@dataclass
class BenchmarkResult:
    """Full benchmark results for a model."""
    benchmark_name: str
    model_id: str
    task_results: list[TaskResult]
    total_tasks: int
    passed_tasks: int
    accuracy: float
    avg_latency_ms: float
    total_usage: dict
    duration_seconds: float

    def to_dict(self) -> dict:
        return {
            "benchmark_name": self.benchmark_name,
            "model_id": self.model_id,
            "total_tasks": self.total_tasks,
            "passed_tasks": self.passed_tasks,
            "accuracy": self.accuracy,
            "avg_latency_ms": self.avg_latency_ms,
            "total_usage": self.total_usage,
            "duration_seconds": self.duration_seconds,
            "tasks": [t.to_dict() for t in self.task_results],
        }
