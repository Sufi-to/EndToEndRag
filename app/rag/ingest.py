"""Embed the corpus and load it into Postgres: python -m app.rag.ingest"""

import asyncio

from app.config import get_settings
from app.rag.chunking import load_corpus, split_corpus
from app.rag.encoders import FastEmbedder
from app.rag.store import PassageStore, open_pool


async def main() -> None:
    settings = get_settings()
    passages = split_corpus(load_corpus())
    embedder = FastEmbedder(settings.embedding_model, settings.model_cache_dir)
    async with open_pool(settings.database_url.get_secret_value(), max_size=2) as pool:
        changed = await PassageStore(pool).ingest(passages, embedder)
    print(f"{'Ingested' if changed else 'Already up to date:'} {len(passages)} passages")


if __name__ == "__main__":
    asyncio.run(main())
