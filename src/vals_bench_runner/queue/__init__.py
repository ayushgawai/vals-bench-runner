"""Celery/Redis task queue configuration."""

import os
from celery import Celery


def create_app() -> Celery:
    """Create and configure the Celery application."""
    broker_url = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0")
    result_backend = os.environ.get("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")

    app = Celery(
        "vals_bench_runner",
        broker=broker_url,
        backend=result_backend,
        include=["vals_bench_runner.queue.tasks"],
    )

    app.conf.update(
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        task_track_started=True,
        task_time_limit=300,
        task_soft_time_limit=240,
        worker_prefetch_multiplier=1,
        task_acks_late=True,
    )
    return app


celery_app = create_app()
