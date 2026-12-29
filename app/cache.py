"""In-memory answer cache with a TTL and a size limit (least recently used goes first)."""

import hashlib
import time
from collections import OrderedDict
from typing import Any


class ResponseCache:
    """Process-local. Swap for Redis when running more than one replica."""

    def __init__(self, ttl_seconds: float = 300, max_entries: int = 1000):
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._entries: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _key(query: str, namespace: str) -> str:
        normalized = " ".join(query.lower().split())
        return hashlib.sha256(f"{namespace}\0{normalized}".encode()).hexdigest()

    def get(self, query: str, namespace: str = "") -> Any | None:
        key = self._key(query, namespace)
        entry = self._entries.get(key)
        if entry is not None:
            stored_at, value = entry
            if time.monotonic() - stored_at < self.ttl:
                self._entries.move_to_end(key)
                self._hits += 1
                return value
            del self._entries[key]
        self._misses += 1
        return None

    def set(self, query: str, value: Any, namespace: str = "") -> None:
        key = self._key(query, namespace)
        self._entries[key] = (time.monotonic(), value)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    @property
    def stats(self) -> dict[str, Any]:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total else 0.0,
            "cached_entries": len(self._entries),
        }
