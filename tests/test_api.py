"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from vals_bench_runner.api.app import app


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_check(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "version" in data


class TestModelsEndpoint:
    def test_list_models(self, client):
        resp = client.get("/api/models")
        assert resp.status_code == 200
        models = resp.json()
        assert len(models) > 0
        assert any(m["id"] == "mock-v1" for m in models)
