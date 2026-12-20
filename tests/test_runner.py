"""Tests for benchmark runner end-to-end."""

import json
import pytest
import os

from vals_bench_runner.benchmarks.config import BenchmarkConfig, BenchmarkTask
from vals_bench_runner.benchmarks.runner import BenchRunner
from vals_bench_runner.benchmarks.results import BenchmarkResult, TaskResult
from vals_bench_runner.storage.local_store import LocalStore
from vals_bench_runner.scoring.scorers import ExactMatchScorer, TokenF1Scorer


class TestBenchmarkConfig:
    def test_from_dict(self):
        data = {
            "name": "test",
            "version": "1.0",
            "description": "desc",
            "tasks": [
                {"id": "t1", "prompt": "hello", "expected": "hi", "category": "g"}
            ],
            "metrics": ["token_f1"],
        }
        config = BenchmarkConfig.from_dict(data)
        assert config.name == "test"
        assert len(config.tasks) == 1
        assert config.tasks[0].expected == "hi"


class TestBenchmarkRunner:
    @pytest.fixture
    def bench_config(self):
        return BenchmarkConfig(
            name="test-bench",
            version="1.0.0",
            description="Test",
            tasks=[
                BenchmarkTask(id="t1", prompt="What is 2+2?", expected="4"),
                BenchmarkTask(id="t2", prompt="What is the capital of France?", expected="Paris"),
            ],
            metrics=["token_f1"],
            threshold=0.5,
        )

    def test_run_with_mock(self, bench_config, tmp_path):
        store = LocalStore(base_path=str(tmp_path / "artifacts"))
        runner = BenchRunner(
            config=bench_config,
            models=["mock-v1"],
            artifact_store=store,
            max_workers=2,
        )
        results = runner.run()
        assert len(results) == 1
        assert results[0].benchmark_name == "test-bench"
        assert results[0].model_id == "mock-v1"
        assert results[0].total_tasks == 2
        assert results[0].accuracy >= 0.0
        assert results[0].accuracy <= 1.0

    def test_run_multiple_models(self, bench_config, tmp_path):
        store = LocalStore(base_path=str(tmp_path / "artifacts"))
        runner = BenchRunner(
            config=bench_config,
            models=["mock-v1", "mock-v2"],
            artifact_store=store,
            max_workers=2,
        )
        results = runner.run()
        assert len(results) == 2
        model_ids = {r.model_id for r in results}
        assert "mock-v1" in model_ids
        assert "mock-v2" in model_ids

    def test_save_results(self, bench_config, tmp_path):
        store = LocalStore(base_path=str(tmp_path / "artifacts"))
        runner = BenchRunner(
            config=bench_config,
            models=["mock-v1"],
            artifact_store=store,
        )
        results = runner.run()
        output_dir = str(tmp_path / "output")
        runner.save_results(results, output_dir)
        result_file = os.path.join(output_dir, "results.json")
        assert os.path.exists(result_file)
        with open(result_file) as f:
            data = json.load(f)
        assert data["benchmark"] == "test-bench"
        assert len(data["results"]) == 1


class TestTaskResult:
    def test_to_dict(self):
        result = TaskResult(
            task_id="t1",
            model_id="m1",
            output="hello",
            scores=[],
            passed=True,
            latency_ms=10.0,
            usage={},
        )
        d = result.to_dict()
        assert d["task_id"] == "t1"
        assert d["passed"] is True

    def test_to_dict_with_error(self):
        result = TaskResult(
            task_id="t1",
            model_id="m1",
            output="",
            scores=[],
            passed=False,
            latency_ms=0.0,
            usage={},
            error="timeout",
        )
        d = result.to_dict()
        assert d["error"] == "timeout"
