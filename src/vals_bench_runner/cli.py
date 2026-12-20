"""CLI entry point using Click."""

import click
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from vals_bench_runner.api.app import start_server
from vals_bench_runner.benchmarks.runner import BenchRunner
from vals_bench_runner.storage.artifact_store import ArtifactStore
from vals_bench_runner.models.registry import ModelRegistry


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """vals-bench-runner: Distributed LLM evaluation runner."""
    pass


@cli.command()
@click.option("--host", default="0.0.0.0", help="Host to bind.")
@click.option("--port", default=8000, help="Port to bind.")
@click.option("--reload", is_flag=True, help="Enable auto-reload.")
def serve(host: str, port: int, reload: bool):
    """Start the FastAPI backend server."""
    import uvicorn
    click.echo(f"Starting server on {host}:{port}")
    uvicorn.run(
        "vals_bench_runner.api.app:app",
        host=host,
        port=port,
        reload=reload,
    )


@cli.command()
@click.argument("bench_config", type=click.Path(exists=True))
@click.option("--model", "-m", multiple=True, required=True, help="Model identifiers.")
@click.option("--output", "-o", default="./results", help="Output directory.")
@click.option("--max-workers", default=4, help="Max parallel workers.")
@click.option("--storage", default="local", type=click.Choice(["local", "s3"]), help="Storage backend.")
@click.option("--s3-bucket", default=None, help="S3 bucket (if storage=s3).")
@click.option("--upload/--no-upload", default=False, help="Upload artifacts to S3.")
def run(
    bench_config: str,
    model: tuple,
    output: str,
    max_workers: int,
    storage: str,
    s3_bucket: str,
    upload: bool,
):
    """Run a benchmark against specified models."""
    import yaml
    import os

    with open(bench_config) as f:
        config = yaml.safe_load(f)

    if storage == "s3":
        artifact_store = ArtifactStore(
            backend="s3",
            bucket=s3_bucket or os.environ.get("BENCH_S3_BUCKET", "vals-bench-artifacts"),
        )
    else:
        artifact_store = ArtifactStore(backend="local", base_path=output)

    runner = BenchRunner(
        config=config,
        models=list(model),
        artifact_store=artifact_store,
        max_workers=max_workers,
        upload_artifacts=upload,
    )
    results = runner.run()
    runner.save_results(results, output)
    click.echo(f"Results saved to {output}")


@cli.command()
@click.argument("prompt")
@click.option("--model", "-m", required=True, help="Model identifier.")
@click.option("--system", "-s", default=None, help="System prompt.")
@click.option("--max-tokens", default=1024, help="Max tokens to generate.")
@click.option("--temperature", default=0.7, help="Sampling temperature.")
def infer(prompt: str, model: str, system: str, max_tokens: int, temperature: float):
    """Run a single inference for quick testing."""
    import asyncio
    from vals_bench_runner.models.base import ModelRequest, Message

    registry = ModelRegistry()
    model_instance = registry.get(model)

    request = ModelRequest(
        messages=[Message(role="user", content=prompt)],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    if system:
        request.messages.insert(0, Message(role="system", content=system))

    response = asyncio.run(model_instance.generate(request))
    click.echo(response.content)


@cli.command()
@click.option("--list", "list_models", is_flag=True, help="List registered models.")
def models(list_models: bool):
    """Manage model registry."""
    registry = ModelRegistry()
    if list_models:
        for mid in registry.list():
            info = registry.get_info(mid)
            click.echo(f"{mid}: provider={info['provider']}, type={info['type']}")


if __name__ == "__main__":
    cli()
