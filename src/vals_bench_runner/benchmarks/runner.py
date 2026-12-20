"""Benchmark runner with parallel execution."""

import os
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from vals_bench_runner.benchmarks.config import BenchmarkConfig
from vals_bench_runner.benchmarks.results import BenchmarkResult, TaskResult
from vals_bench_runner.models.base import ModelRequest, Message
from vals_bench_runner.models.registry import ModelRegistry
from vals_bench_runner.scoring.scorers import get_scorer


class BenchRunner:
    """Runs benchmarks against multiple models in parallel."""

    def __init__(
        self,
        config: BenchmarkConfig,
        models: list[str],
        artifact_store: Any = None,
        max_workers: int = 4,
        upload_artifacts: bool = False,
    ):
        self.config = config
        self.model_ids = models
        self.artifact_store = artifact_store
        self.max_workers = max_workers
        self.upload_artifacts = upload_artifacts
        self.registry = ModelRegistry()

    def _run_single_task(self, model_id: str, task: Any) -> TaskResult:
        """Run a single task against a single model."""
        from vals_bench_runner.models.registry import ModelRegistry
        registry = ModelRegistry()
        try:
            model = registry.get(model_id)
            request = ModelRequest(
                messages=[Message(role="user", content=task.prompt)],
                max_tokens=1024,
                temperature=0.0,
            )
            response = model.generate(request)
            scores = []
            all_passed = True
            for metric_name in self.config.metrics:
                scorer = get_scorer(metric_name)
                result = scorer.score(
                    output=response.content,
                    expected=task.expected,
                    task=task.prompt,
                )
                scores.append(result)
                if not result.passed:
                    all_passed = False
            return TaskResult(
                task_id=task.id,
                model_id=model_id,
                output=response.content,
                scores=scores,
                passed=all_passed,
                latency_ms=response.latency_ms,
                usage=response.usage,
            )
        except Exception as e:
            return TaskResult(
                task_id=task.id,
                model_id=model_id,
                output="",
                scores=[],
                passed=False,
                latency_ms=0.0,
                usage={},
                error=str(e),
            )

    def run(self) -> list[BenchmarkResult]:
        """Run the full benchmark against all models."""
        results = []
        for model_id in self.model_ids:
            start = time.perf_counter()
            task_results = []
            total_latency = 0.0
            total_usage = {"prompt_tokens": 0, "completion_tokens": 0}

            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {
                    executor.submit(self._run_single_task, model_id, task): task
                    for task in self.config.tasks
                }
                for future in as_completed(futures):
                    result = future.result()
                    task_results.append(result)
                    total_latency += result.latency_ms
                    total_usage["prompt_tokens"] += result.usage.get("prompt_tokens", 0)
                    total_usage["completion_tokens"] += result.usage.get("completion_tokens", 0)

            task_results.sort(key=lambda r: r.task_id)
            passed = sum(1 for t in task_results if t.passed)
            duration = time.perf_counter() - start
            avg_latency = total_latency / len(task_results) if task_results else 0.0

            result = BenchmarkResult(
                benchmark_name=self.config.name,
                model_id=model_id,
                task_results=task_results,
                total_tasks=len(task_results),
                passed_tasks=passed,
                accuracy=passed / len(task_results) if task_results else 0.0,
                avg_latency_ms=avg_latency,
                total_usage=total_usage,
                duration_seconds=duration,
            )
            results.append(result)

            if self.artifact_store and self.upload_artifacts:
                import json
                artifacts = json.dumps(result.to_dict())
                self.artifact_store.upload(
                    f"results/{self.config.name}/{model_id}/result.json",
                    artifacts,
                )

        return results

    def save_results(self, results: list[BenchmarkResult], output_dir: str):
        """Save results to disk."""
        os.makedirs(output_dir, exist_ok=True)
        import json
        all_data = {
            "benchmark": self.config.name,
            "version": self.config.version,
            "results": [r.to_dict() for r in results],
        }
        path = os.path.join(output_dir, "results.json")
        with open(path, "w") as f:
            json.dump(all_data, f, indent=2)
