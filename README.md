# EndToEndRag

EndToEndRag is a FastAPI chat service powered by LangGraph and Google Gemini.
It applies input and output security checks, deduplicates responses with a TTL
cache, limits requests per client IP address, and exposes structured logs and
in-memory operational metrics. LangSmith tracing decorates the endpoint and
agent workflow.

## Features

- Gemini primary and fallback models through `langchain-google-genai`
- LangGraph workflow with graceful model-failure handling
- Prompt-injection pattern detection and input sanitization
- PII masking for email addresses, US phone numbers, SSNs, and card numbers
- In-memory, case-insensitive response cache with a configurable TTL
- Per-client-IP request rate limiting
- JSON logs, request metrics, cache statistics, and health checks

## Requirements

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/)
- A Google AI Studio API key for Gemini
- LangSmith credentials and endpoint

## Setup

Install the project and development dependencies:

```bash
uv sync --all-groups
```

Create your local configuration from the sample file:

```bash
cp .env.example .env
```

Fill in the required values in `.env`:

```dotenv
GEMINI_API_KEY=your_google_ai_studio_api_key
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_PROJECT=endtoendrag
LANGSMITH_TRACING=true
```

`PRIMARY_MODEL` and `FALLBACK_MODEL` both default to
`gemini-2.5-flash-lite`. The remaining available settings are documented in
[.env.example](.env.example).

## Run

Start the API with hot reload:

```bash
uv run uvicorn app.main:app --reload --port 8000
```

The OpenAPI interface is available at `http://127.0.0.1:8000/docs`.

## API

### `POST /chat`

Send a chat message, optionally associating it with a caller-provided thread
identifier:

```bash
curl http://127.0.0.1:8000/chat \
	-H 'content-type: application/json' \
	-d '{"message":"What is retrieval-augmented generation?","thread_id":"demo-1"}'
```

A successful response contains `response`, `thread_id`, `model_used`,
`cached`, `processing_time_ms`, and `timestamp`. `model_used` is `primary`,
`fallback`, `error_handler`, or `cache`.

Messages must contain 1 to 10,000 characters. A request blocked by the input
security filter returns `400`; a rate-limited request returns `429`; an
unexpected agent invocation failure returns `500`.

### Operational endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Returns component initialization status and environment. |
| `GET /metrics` | Returns process-local request, error, latency, token-estimate, and cache-hit metrics. |
| `GET /cache/stats` | Returns cache entry, hit, and miss statistics. |

## Request Flow

1. FastAPI validates the request body and applies the configured rate limit.
2. The security pipeline rejects matching prompt-injection patterns, sanitizes
	 delimiters, and masks supported PII before the model is called.
3. The response cache checks the normalized message. A hit returns immediately.
4. LangGraph invokes the primary Gemini model. If it fails, the graph tries the
	 fallback model when `MAX_RETRIES` permits it; otherwise it returns a
	 graceful error message.
5. Output validation masks detected PII and blocks matching harmful-content
	 patterns. The result is cached and returned.
6. The service writes structured logs and updates in-memory metrics.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the component design, data flow, and
current deployment constraints.

## Test

Run the test suite with:

```bash
uv run pytest
```

## Current Constraints

- Cache entries and metrics are stored in memory, reset on restart, and are not
	shared across processes or replicas.
- `thread_id` is returned to the client but does not create persisted
	conversation history or affect the agent state.
- Security filters are pattern based and should be supplemented with
	application-specific controls in a production deployment.
