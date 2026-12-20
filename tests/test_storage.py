"""Tests for storage backends."""

import os
import json
import pytest

from vals_bench_runner.storage.local_store import LocalStore
from vals_bench_runner.storage.artifact_store import ArtifactStore


@pytest.fixture
def tmp_store(tmp_path):
    return LocalStore(base_path=str(tmp_path / "artifacts"))


class TestLocalStore:
    def test_upload_and_download(self, tmp_store):
        key = "test/result.json"
        data = '{"hello": "world"}'
        path = tmp_store.upload(key, data)
        assert os.path.exists(path)
        result = tmp_store.download(key)
        assert json.loads(result) == {"hello": "world"}

    def test_list(self, tmp_store):
        tmp_store.upload("a/1.json", '{"a": 1}')
        tmp_store.upload("b/2.json", '{"b": 2}')
        files = tmp_store.list()
        assert len(files) == 2

    def test_list_with_prefix(self, tmp_store):
        tmp_store.upload("x/1.json", '{"a": 1}')
        tmp_store.upload("y/2.json", '{"b": 2}')
        files = tmp_store.list("x")
        assert len(files) == 1
        assert "x/1.json" in files

    def test_delete(self, tmp_store):
        tmp_store.upload("del.json", "data")
        assert tmp_store.delete("del.json")
        assert not os.path.exists(os.path.join(tmp_store.base_path, "del.json"))

    def test_delete_missing(self, tmp_store):
        assert not tmp_store.delete("nonexistent.json")


class TestArtifactStoreFactory:
    def test_local_backend(self, tmp_path):
        store = ArtifactStore(backend="local", base_path=str(tmp_path))
        path = store.upload("test.json", '{"x": 1}')
        assert os.path.exists(path)
        data = store.download("test.json")
        assert json.loads(data) == {"x": 1}
