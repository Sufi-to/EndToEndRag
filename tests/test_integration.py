"""Real Postgres + pgvector. Skipped unless TEST_DATABASE_URL is set; CI always sets it."""

import os

import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from app.agent import DailyBudget, RagAgent
from app.cache import ResponseCache
from app.rag.retriever import Mode, Retriever
from app.rag.store import PassageStore, open_pool

from .conftest import FakeModel, HashEmbedder, make_hit

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set"),
]

PASSAGES = [
    make_hit("5", "Social scoring by public authorities is prohibited.").passage,
    make_hit("50", "Users shall be informed that they interact with a chatbot.").passage,
    make_hit("99", "Fines may reach EUR 35 000 000.").passage,
]


@pytest.fixture
async def pool():
    async with open_pool(URL, max_size=4) as pool:
        async with pool.connection() as conn:
            await conn.execute("DROP TABLE IF EXISTS postings, snippets, passages, corpus_meta")
        yield pool


async def test_ingest_is_atomic_and_idempotent(pool):
    store = PassageStore(pool)
    assert await store.version() is None
    assert await store.ingest(PASSAGES, HashEmbedder()) is True
    version = await store.version()
    assert await store.ingest(PASSAGES, HashEmbedder()) is False
    assert await store.ingest(PASSAGES[:1], HashEmbedder()) is True
    assert await store.version() != version
    assert len(await store.vector_search([1.0] * 384, 10)) == 1

    with pytest.raises(Exception, match="duplicate key"):
        await store.ingest([PASSAGES[1], PASSAGES[1]], HashEmbedder())
    [survivor] = await store.vector_search([1.0] * 384, 10)
    assert survivor.passage == PASSAGES[0]


async def test_searches(pool):
    store = PassageStore(pool)
    await store.ingest(PASSAGES, HashEmbedder())
    [best] = await store.vector_search(HashEmbedder().embed_query("social scoring prohibited"), 1)
    assert best.passage == PASSAGES[0]
    # Stemming, OR semantics, and quotes or operators in user input are all handled.
    [best, *_] = await store.keyword_search("What's the 'fine' & | ! for \\ it?", 5)
    assert best.passage == PASSAGES[2]
    assert await store.keyword_search("the of and", 5) == []
    # A rare word outweighs a common one, however often the common one occurs.
    await store.ingest(
        [
            make_hit("1", "article article article article").passage,
            make_hit("2", "article zebra").passage,
            make_hit("3", "article").passage,
        ],
        HashEmbedder(),
    )
    [best, *_] = await store.keyword_search("article zebra", 3)
    assert best.passage.provision == "AI Act/article/2"


async def test_hybrid_search(pool):
    store = PassageStore(pool)
    await store.ingest(PASSAGES, HashEmbedder())
    hits = await Retriever(store, HashEmbedder(), None).search("chatbot", mode=Mode.HYBRID)
    assert hits[0].passage == PASSAGES[1]


async def test_conversation_survives_a_restart(pool):
    store = PassageStore(pool)
    await store.ingest(PASSAGES, HashEmbedder())

    class NoRerank:
        def score(self, query, texts):
            return [1.0] * len(texts)

    async def agent(model):
        saver = AsyncPostgresSaver(pool, serde=JsonPlusSerializer())
        await saver.setup()
        retriever = Retriever(store, HashEmbedder(), NoRerank())
        return RagAgent(
            retriever,
            ResponseCache(),
            DailyBudget(9),
            primary=model,
            fallback=None,
            checkpointer=saver,
        )

    thread = os.urandom(8).hex()
    await (await agent(FakeModel("Banned [1]."))).ask("social scoring", thread)
    model = FakeModel("social scoring fines", "High [1].")
    result = await (await agent(model)).ask("and fines?", thread)
    assert "User: social scoring" in model.prompts[0]
    assert len(result["messages"]) == 4
