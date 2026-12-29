"""HTTP API: a cited question-answering service over the EU AI Act and the GDPR."""

import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import SecretStr
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app import security
from app.agent import BudgetExceededError, DailyBudget, LLMUnavailableError, RagAgent
from app.cache import ResponseCache
from app.config import Settings, get_settings
from app.models import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    HealthResponse,
    MetricsResponse,
    SearchHit,
    Source,
)
from app.monitoring import MetricsCollector, get_logger
from app.rag.encoders import FastEmbedder, FastReranker
from app.rag.retriever import Retriever
from app.rag.store import PassageStore, open_pool

load_dotenv()  # LangSmith reads its settings straight from the process environment.

VERSION = "2.0.0"
STATIC = Path(__file__).parent / "static"
logger = get_logger()


@dataclass
class Services:
    agent: RagAgent
    retriever: Any
    cache: ResponseCache
    corpus_version: str | None
    ping: Callable[[], Any]
    metrics: MetricsCollector = field(default_factory=MetricsCollector)


def _gemini(model: str, key: SecretStr, timeout: float) -> Any:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model, api_key=key, temperature=0, timeout=timeout, max_retries=1
    )


@asynccontextmanager
async def build_services(settings: Settings) -> AsyncIterator[Services]:
    async with open_pool(settings.database_url.get_secret_value()) as pool:
        store = PassageStore(pool)
        version = await store.version()
        if version is None:
            raise RuntimeError("The database has no corpus; run `python -m app.rag.ingest`")
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()

        retriever = Retriever(
            store,
            FastEmbedder(settings.embedding_model, settings.model_cache_dir),
            FastReranker(settings.reranker_model, settings.model_cache_dir),
            candidates=settings.candidates,
        )
        cache = ResponseCache(settings.cache_ttl_seconds, settings.cache_max_entries)
        key, timeout = settings.gemini_api_key, settings.llm_timeout_seconds
        agent = RagAgent(
            retriever,
            cache,
            DailyBudget(settings.daily_llm_call_limit),
            primary=_gemini(settings.primary_model, key, timeout) if key else None,
            fallback=_gemini(settings.fallback_model, key, timeout) if key else None,
            checkpointer=checkpointer,
            cache_namespace=f"{version}:{settings.primary_model}",
            top_k=settings.top_k,
            min_relevance=settings.min_relevance,
        )

        async def ping() -> None:
            async with pool.connection(timeout=2) as conn:
                await conn.execute("SELECT 1")

        yield Services(agent, retriever, cache, version, ping)


def _excerpt(text: str, limit: int = 400) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def create_app(
    build: Callable[[Settings], AbstractAsyncContextManager[Services]] = build_services,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        logger.setLevel(settings.log_level.upper())
        async with build(settings) as services:
            app.state.services = services
            logger.info(
                "Ready",
                extra={
                    "extra_data": {
                        "environment": settings.app_env,
                        "corpus_version": services.corpus_version,
                        "llm_configured": services.agent.llm_configured,
                        "tracing": settings.langsmith_tracing,
                    }
                },
            )
            yield
            logger.info("Shutting down", extra={"extra_data": services.metrics.summary})

    app = FastAPI(
        title="EndToEndRag",
        description="Cited answers about the EU AI Act and the GDPR.",
        version=VERSION,
        lifespan=lifespan,
    )
    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter

    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(request: Request, exc: RateLimitExceeded) -> JSONResponse:
        return JSONResponse({"detail": "Too many requests. Please slow down."}, status_code=429)

    @app.post(
        "/chat",
        response_model=ChatResponse,
        responses={c: {"model": ErrorResponse} for c in (400, 429, 500, 503)},
    )
    @limiter.limit(lambda: get_settings().rate_limit)
    async def chat(request: Request, body: ChatRequest) -> ChatResponse:
        services: Services = request.app.state.services
        log: dict[str, Any] = {"thread_id": str(body.thread_id)}
        started = time.perf_counter()

        allowed, message, notes = security.check_input(body.message)
        if not allowed:
            services.metrics.record_blocked()
            logger.warning("Request blocked", extra={"extra_data": {**log, "notes": notes}})
            raise HTTPException(400, "Your message was blocked by our security filters.")
        if not message:
            raise HTTPException(400, "Your message is empty.")

        try:
            result = await services.agent.ask(message, str(body.thread_id))
        except BudgetExceededError:
            services.metrics.record_error()
            logger.warning("Daily LLM budget reached", extra={"extra_data": log})
            raise HTTPException(
                503, "The demo has reached its daily limit. Search still works; try chat tomorrow."
            ) from None
        except LLMUnavailableError:
            services.metrics.record_error()
            logger.error("No model available", extra={"extra_data": log})
            raise HTTPException(
                503, "The language model is unavailable. Please try again in a moment."
            ) from None
        except Exception as error:
            services.metrics.record_error()
            logger.error(
                "Request failed",
                extra={"extra_data": {**log, "error_type": type(error).__name__}},
            )
            raise HTTPException(500, "Something went wrong while answering.") from error

        elapsed = round((time.perf_counter() - started) * 1000, 2)
        services.metrics.record_answer(
            elapsed,
            input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"],
            cached=result["cached"],
            refused=result["refused"],
        )
        logger.info(
            "Request completed",
            extra={
                "extra_data": {
                    **log,
                    "model_used": result["model_used"],
                    "refused": result["refused"],
                    "sources": [s["citation"] for s in result["sources"]],
                    "notes": notes,
                    "latency_ms": elapsed,
                }
            },
        )
        return ChatResponse(
            response=result["answer"],
            sources=[
                Source(
                    number=s["number"],
                    citation=s["citation"],
                    title=s["title"],
                    url=s["url"],
                    excerpt=_excerpt(s["content"]),
                )
                for s in result["sources"]
            ],
            refused=result["refused"],
            thread_id=body.thread_id,
            model_used=result["model_used"],
            cached=result["cached"],
            security_notes=notes,
            processing_time_ms=elapsed,
        )

    @app.get("/search", response_model=list[SearchHit])
    @limiter.limit(lambda: get_settings().rate_limit)
    async def search(
        request: Request,
        q: Annotated[str, Query(min_length=1, max_length=2000)],
        limit: Annotated[int, Query(ge=1, le=20)] = 5,
    ) -> list[SearchHit]:
        """Retrieval only: the passages the model would see. Works without a Gemini key."""
        hits = await request.app.state.services.retriever.search(q, limit=limit)
        return [
            SearchHit(
                citation=h.passage.citation,
                title=h.passage.title,
                url=h.passage.url,
                score=round(h.score, 4),
                excerpt=h.snippet.split("\n", 1)[1],
            )
            for h in hits
        ]

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> JSONResponse:
        """503 when the database is down. A missing LLM key only degrades the service."""
        services: Services = request.app.state.services
        try:
            await services.ping()
            database = True
        except Exception:
            database = False
        checks = {"database": database, "llm_configured": services.agent.llm_configured}
        body = HealthResponse(
            status="healthy" if all(checks.values()) else "degraded" if database else "unhealthy",
            environment=get_settings().app_env,
            corpus_version=services.corpus_version,
            checks=checks,
        )
        return JSONResponse(body.model_dump(), status_code=200 if database else 503)

    @app.get("/metrics", response_model=MetricsResponse)
    async def metrics(request: Request) -> dict[str, Any]:
        return request.app.state.services.metrics.summary

    @app.get("/cache/stats")
    async def cache_stats(request: Request) -> dict[str, Any]:
        return request.app.state.services.cache.stats

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
