"""Model registry endpoint."""

from fastapi import APIRouter
from pydantic import BaseModel


router = APIRouter()


class ModelInfo(BaseModel):
    id: str
    provider: str
    provider_name: str
    type: str


@router.get("/models", response_model=list[ModelInfo])
async def list_models():
    """List all registered models."""
    from vals_bench_runner.models.registry import ModelRegistry
    registry = ModelRegistry()
    return [ModelInfo(**registry.get_info(mid)) for mid in registry.list()]
