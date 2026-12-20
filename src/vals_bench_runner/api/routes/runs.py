"""Benchmark run endpoints."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel


router = APIRouter()


class RunRequest(BaseModel):
    benchmark_config: dict
    model_ids: list[str]
    max_workers: int = 4


class RunResponse(BaseModel):
    run_id: str
    status: str
    results: list = []


@router.post("/runs", response_model=RunResponse)
async def create_run(request: RunRequest):
    """Run a benchmark evaluation."""
    try:
        from vals_bench_runner.benchmarks.config import BenchmarkConfig
        from vals_bench_runner.benchmarks.runner import BenchRunner
        from vals_bench_runner.models.registry import ModelRegistry
        from vals_bench_runner.storage.local_store import LocalStore
        import uuid

        bench_config = BenchmarkConfig.from_dict(request.benchmark_config)
        registry = ModelRegistry()
        for mid in request.model_ids:
            registry.register(mid, "mock")

        store = LocalStore(base_path="./artifacts")
        runner = BenchRunner(
            config=bench_config,
            models=request.model_ids,
            artifact_store=store,
            max_workers=request.max_workers,
        )
        results = runner.run()
        runner.save_results(results, "./results")

        return RunResponse(
            run_id=str(uuid.uuid4())[:8],
            status="completed",
            results=[r.to_dict() for r in results],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
