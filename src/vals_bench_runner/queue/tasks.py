"""Celery tasks for async benchmark execution."""

from typing import Any

from vals_bench_runner.benchmarks.config import BenchmarkConfig
from vals_bench_runner.benchmarks.runner import BenchRunner
from vals_bench_runner.models.base import ModelRequest, Message
from vals_bench_runner.models.registry import ModelRegistry
from vals_bench_runner.scoring.scorers import get_scorer


def _run_benchmark_job(job_id: str, config: dict, model_ids: list[str]) -> dict:
    """Run a benchmark job — called by Celery workers."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from vals_bench_runner.benchmarks.config import BenchmarkConfig
    from vals_bench_runner.benchmarks.results import BenchmarkResult, TaskResult
    import time

    bench_config = BenchmarkConfig.from_dict(config)
    registry = ModelRegistry()
    results = []

    for model_id in model_ids:
        start = time.perf_counter()
        task_results = []
        total_latency = 0.0

        def run_task(model_id: str, task) -> TaskResult:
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
                for metric_name in bench_config.metrics:
                    scorer = get_scorer(metric_name)
                    r = scorer.score(
                        output=response.content,
                        expected=task.expected,
                        task=task.prompt,
                    )
                    scores.append(r)
                    if not r.passed:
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

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                executor.submit(run_task, model_id, task): task
                for task in bench_config.tasks
            }
            for future in as_completed(futures):
                task_results.append(future.result())
                total_latency += task_results[-1].latency_ms

        task_results.sort(key=lambda r: r.task_id)
        passed = sum(1 for t in task_results if t.passed)
        duration = time.perf_counter() - start

        results.append(BenchmarkResult(
            benchmark_name=bench_config.name,
            model_id=model_id,
            task_results=task_results,
            total_tasks=len(task_results),
            passed_tasks=passed,
            accuracy=passed / len(task_results) if task_results else 0.0,
            avg_latency_ms=total_latency / len(task_results) if task_results else 0.0,
            total_usage={},
            duration_seconds=duration,
        ))

    return {
        "job_id": job_id,
        "benchmark": bench_config.name,
        "results": [r.to_dict() for r in results],
    }
