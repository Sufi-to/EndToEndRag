import time

from app.cache import ResponseCache


def test_hit_ignores_case_and_spacing():
    cache = ResponseCache()
    cache.set("What is Python?", "a language")
    assert cache.get("  what is   PYTHON? ") == "a language"
    assert cache.get("What is Java?") is None
    assert cache.stats == {"hits": 1, "misses": 1, "hit_rate": 0.5, "cached_entries": 1}


def test_entries_expire(monkeypatch):
    now = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    cache = ResponseCache(ttl_seconds=10)
    cache.set("q", "a")
    now = 1009.9
    assert cache.get("q") == "a"
    now = 1010.0
    assert cache.get("q") is None
    assert cache.stats["cached_entries"] == 0


def test_size_is_bounded_and_drops_least_recently_used():
    cache = ResponseCache(max_entries=2)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a")
    cache.set("c", 3)
    assert (cache.get("a"), cache.get("b"), cache.get("c")) == (1, None, 3)


def test_namespaces_are_separate():
    cache = ResponseCache()
    cache.set("q", "old corpus", namespace="v1")
    assert cache.get("q", namespace="v2") is None
