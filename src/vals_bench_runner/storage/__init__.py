"""Artifact storage backends: local filesystem and AWS S3."""

import os
import io
import json
from typing import Optional

from vals_bench_runner.storage.local_store import LocalStore
from vals_bench_runner.storage.s3_store import S3Store


class ArtifactStore:
    """Unified artifact store that delegates to a backend."""

    def __init__(self, backend: str = "local", **kwargs):
        if backend == "s3":
            self._backend = S3Store(**kwargs)
        else:
            self._backend = LocalStore(**kwargs)
        self.backend_name = backend

    def upload(self, key: str, data: str, content_type: str = "application/json") -> str:
        return self._backend.upload(key, data, content_type)

    def download(self, key: str) -> str:
        return self._backend.download(key)

    def list(self, prefix: str = "") -> list[str]:
        return self._backend.list(prefix)

    def delete(self, key: str) -> bool:
        return self._backend.delete(key)
