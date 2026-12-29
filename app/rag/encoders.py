"""Local ONNX models for embedding and reranking. No API key, no per-query cost."""

from collections.abc import Iterable
from typing import Protocol

EMBEDDING_DIM = 384


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedder:
    def __init__(self, model: str, cache_dir: str | None = None):
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Batches are padded to their longest text, so group texts of similar length.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors: list[list[float]] = [[]] * len(texts)
        embedded = self._model.embed([texts[i] for i in order], batch_size=32)
        for i, vector in zip(order, embedded, strict=True):
            vectors[i] = vector.tolist()
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vectors: Iterable = self._model.query_embed(text)
        return next(iter(vectors)).tolist()


class FastReranker:
    def __init__(self, model: str, cache_dir: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model, cache_dir=cache_dir)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, texts)]


if __name__ == "__main__":  # Download both models into the cache (used by the Dockerfile).
    from app.config import get_settings

    settings = get_settings()
    FastEmbedder(settings.embedding_model, settings.model_cache_dir)
    FastReranker(settings.reranker_model, settings.model_cache_dir)
