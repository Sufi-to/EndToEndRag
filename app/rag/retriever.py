"""Hybrid retrieval: vectors + BM25, rank fusion, then cross-encoder reranking.

Matching happens on short snippets; what comes back is the best snippet of each distinct
passage, so the model gets enough surrounding text and never sees a passage twice.
"""

import asyncio
from collections import defaultdict
from dataclasses import replace
from enum import StrEnum
from typing import Protocol

from app.rag.encoders import Embedder, Reranker
from app.rag.store import Hit

RRF_K = 60  # The constant from the original reciprocal rank fusion paper.


class Mode(StrEnum):
    VECTOR = "vector"
    KEYWORD = "keyword"
    HYBRID = "hybrid"
    RERANKED = "hybrid+rerank"


class SearchStore(Protocol):
    async def vector_search(self, vector: list[float], limit: int) -> list[Hit]: ...
    async def keyword_search(self, text: str, limit: int) -> list[Hit]: ...


def fuse(rankings: list[list[Hit]]) -> list[Hit]:
    """Reciprocal rank fusion. Uses ranks only, since the two scores aren't comparable."""
    scores: dict[int, float] = defaultdict(float)
    hits: dict[int, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.snippet_id] += 1 / (RRF_K + rank)
            hits[hit.snippet_id] = hit
    ordered = sorted(scores, key=lambda id_: (-scores[id_], id_))
    return [replace(hits[id_], score=scores[id_]) for id_ in ordered]


def best_per_passage(hits: list[Hit]) -> list[Hit]:
    best: dict[str, Hit] = {}
    for hit in hits:
        best.setdefault(hit.passage.id, hit)
    return list(best.values())


class Retriever:
    def __init__(
        self, store: SearchStore, embedder: Embedder, reranker: Reranker, candidates: int = 20
    ):
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._candidates = candidates

    async def search(self, query: str, limit: int = 5, mode: Mode = Mode.RERANKED) -> list[Hit]:
        """Best passages first. Scores are only comparable within one mode."""
        return best_per_passage(await self._rank(query, mode))[:limit]

    async def _rank(self, query: str, mode: Mode) -> list[Hit]:
        if mode is Mode.KEYWORD:
            return await self._store.keyword_search(query, self._candidates)
        # The encoders are CPU-bound; keep them off the event loop.
        vector = await asyncio.to_thread(self._embedder.embed_query, query)
        if mode is Mode.VECTOR:
            return await self._store.vector_search(vector, self._candidates)

        by_vector, by_keyword = await asyncio.gather(
            self._store.vector_search(vector, self._candidates),
            self._store.keyword_search(query, self._candidates),
        )
        fused = fuse([by_vector, by_keyword])[: self._candidates]
        if mode is Mode.HYBRID or not fused:
            return fused
        scores = await asyncio.to_thread(self._reranker.score, query, [h.snippet for h in fused])
        reranked = [replace(h, score=s) for h, s in zip(fused, scores, strict=True)]
        return sorted(reranked, key=lambda h: -h.score)
