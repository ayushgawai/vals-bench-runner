"""FastAPI application setup."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from vals_bench_runner.api.routes import health, runs, models as model_routes


def create_app() -> FastAPI:
    app = FastAPI(
        title="vals-bench-runner API",
        description="Distributed LLM evaluation runner API",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router, prefix="/api", tags=["health"])
    app.include_router(runs.router, prefix="/api", tags=["runs"])
    app.include_router(model_routes.router, prefix="/api", tags=["models"])
    return app


app = create_app()
