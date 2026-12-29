"""Shared fakes. The suite makes no network calls and needs no API keys."""

import asyncio
import hashlib
import os
from collections.abc import Callable
from contextlib import asynccontextmanager

# Set before app.main runs load_dotenv(), so that a developer's own .env can neither
# send test traffic to LangSmith nor change what the tests see.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["GEMINI_API_KEY"] = ""
os.environ["RATE_LIMIT"] = "1000/minute"

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent import DailyBudget, RagAgent
from app.cache import ResponseCache
from app.main import Services, create_app
from app.rag.chunking import Passage
from app.rag.encoders import EMBEDDING_DIM
from app.rag.store import Hit


def make_hit(
    number: str = "5", content: str = "Social scoring is prohibited.", score: float = 5
) -> Hit:
    passage = Passage(
        id=f"AI Act/article/{number}#0",
        provision=f"AI Act/article/{number}",
        citation=f"AI Act, Article {number}(1)",
        title="Prohibited AI practices",
        url=f"https://example.test/#art_{number}",
        content=content,
    )
    return Hit(passage, passage.snippets[0], int(number), score)


class FakeModel:
    """Answers from a list of replies or a function of the user prompt."""

    def __init__(self, *replies: str | Exception, delay: float = 0):
        self.replies = list(replies)
        self.delay = delay
        self.prompts: list[str] = []

    async def ainvoke(self, messages):
        self.prompts.append(messages[-1].content)
        await asyncio.sleep(self.delay)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(
            reply, usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        )


class FakeRetriever:
    def __init__(self, hits: list[Hit] | None = None):
        self.hits = [make_hit(), make_hit("50", score=4)] if hits is None else hits
        self.queries: list[str] = []

    async def search(self, query: str, limit: int = 5) -> list[Hit]:
        self.queries.append(query)
        return self.hits[:limit]


class HashEmbedder:
    """Deterministic bag-of-words vectors: enough to exercise storage and search."""

    name = "hash-embedder"

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * EMBEDDING_DIM
        for word in text.lower().split():
            digest = hashlib.sha256(word.strip(".,?:").encode()).digest()
            vector[int.from_bytes(digest[:4]) % EMBEDDING_DIM] += 1
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


@pytest.fixture
def make_agent() -> Callable[..., RagAgent]:
    def make(primary=None, fallback=None, retriever=None, **kwargs) -> RagAgent:
        return RagAgent(
            retriever or FakeRetriever(),
            kwargs.pop("cache", None) or ResponseCache(),
            kwargs.pop("budget", None) or DailyBudget(100),
            primary=primary,
            fallback=fallback,
            checkpointer=InMemorySaver(),
            **kwargs,
        )

    return make


@pytest.fixture
def client_for():
    """An HTTP client for an app wired to the given agent."""

    @asynccontextmanager
    async def make(agent: RagAgent, ping=None):
        async def healthy() -> None: ...

        services = Services(agent, agent._retriever, agent._cache, "test", ping or healthy)

        @asynccontextmanager
        async def build(settings):
            yield services

        app = create_app(build)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            client.services = services
            yield client

    return make
