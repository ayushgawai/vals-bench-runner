"""Local filesystem artifact store."""

import os
from typing import Optional


class LocalStore:
    """Stores artifacts on the local filesystem."""

    def __init__(self, base_path: str = "./artifacts"):
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)

    def upload(self, key: str, data: str, content_type: str = "application/json") -> str:
        path = os.path.join(self.base_path, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(data)
        return path

    def download(self, key: str) -> str:
        path = os.path.join(self.base_path, key)
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def list(self, prefix: str = "") -> list[str]:
        prefix_path = os.path.join(self.base_path, prefix)
        if not os.path.exists(prefix_path):
            return []
        results = []
        for root, dirs, files in os.walk(prefix_path):
            for fname in files:
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, self.base_path)
                results.append(rel)
        return sorted(results)

    def delete(self, key: str) -> bool:
        path = os.path.join(self.base_path, key)
        if os.path.exists(path):
            os.remove(path)
            return True
        return False
