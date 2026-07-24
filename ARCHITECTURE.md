# Architecture Design

## Overview

EndToEndRag is a synchronous FastAPI service that accepts one chat message at
a time and produces one Gemini response. The service composes request
validation, security filtering, cache lookup, an in-process LangGraph agent,
output validation, and operational telemetry.

## Components

| Component | Responsibility | State and boundary |
| --- | --- | --- |
| FastAPI application | Owns application lifecycle, routes, response schemas, and exception handling. | Runs in the API process. |
| SlowAPI limiter | Limits `POST /chat` requests by remote IP address. | Limiter storage is process-local by default. |
| Security pipeline | Rejects selected prompt-injection patterns, sanitizes input, masks supported PII, and validates model output. | Stateless Python components. |
| Response cache | Stores responses under a SHA-256 hash of the normalized message. | In-memory TTL cache in the API process. |
| ProductionAgent | Creates and invokes the LangGraph state machine. | Holds primary and fallback Gemini client instances. |
| LangGraph workflow | Invokes the primary model, attempts fallback after an eligible failure, or produces a graceful failure response. | Per-request graph state. |
| Gemini API | Generates model responses through `ChatGoogleGenerativeAI`. | External Google service. |
| Monitoring | Emits JSON log records and maintains request aggregates. | In-memory metrics plus stdout logs. |
| LangSmith | Receives traces from decorated endpoint, agent, and security operations when configured. | External observability service. |

## Request Flow

```mermaid
sequenceDiagram
    actor Client
    participant API as FastAPI /chat
    participant Limit as SlowAPI limiter
    participant Security as Security pipeline
    participant Cache as Response cache
    participant Graph as LangGraph agent
    participant Gemini as Gemini API
    participant Metrics as Metrics and JSON logs
    participant Smith as LangSmith

    Client->>API: POST /chat {message, thread_id}
    API->>Limit: enforce per-IP limit
    Limit-->>API: allow or 429
    API->>Smith: trace endpoint
    API->>Security: check and sanitize input
    alt input rejected
        Security-->>API: blocked
        API->>Metrics: record error
        API-->>Client: 400
    else input allowed
        Security-->>API: cleaned message
        API->>Cache: get(normalized message)
        alt cache hit
            Cache-->>API: response
            API->>Metrics: record cache hit
            API-->>Client: response with model_used=cache
        else cache miss
            API->>Graph: invoke(cleaned message)
            Graph->>Smith: trace agent invocation
            Graph->>Gemini: invoke primary model
            alt primary model fails and fallback is eligible
                Graph->>Gemini: invoke fallback model
            end
            Gemini-->>Graph: model response or failure
            Graph-->>API: response and model marker
            API->>Security: validate output
            Security-->>API: validated response
            API->>Cache: set(normalized message, response)
            API->>Metrics: record request, latency, token estimates
            API-->>Client: chat response
        end
    end
```

## Lifecycle and API Surface

At FastAPI startup, the lifespan function loads `Settings` and initializes the
security pipeline, response cache, metrics collector, and `ProductionAgent`.
Health checks expose whether the agent, security pipeline, and cache were
initialized. Metrics and cache-statistics endpoints expose their respective
in-process summaries.

The chat request consists of `message` and an optional `thread_id`. The
identifier is echoed in the response and included in logs, but it is not used
to restore or persist conversation state. Each graph invocation starts with a
single `HumanMessage`.

## Failure Handling

- Input security rejection results in HTTP `400`.
- SlowAPI emits HTTP `429` when the remote IP exceeds `RATE_LIMIT`.
- A primary-model exception routes to the fallback model only when
  `retry_count < MAX_RETRIES`; the implementation performs one fallback call,
  rather than repeated retries.
- If the fallback fails, the agent returns a controlled user-facing error
  response marked `error_handler`.
- An exception escaping `agent.invoke` results in HTTP `500` and an error
  metric.

## Deployment Considerations

The current design is suitable for a single-process development or small-scale
deployment. Production scaling needs explicit replacements for process-local
components:

| Current behavior | Production direction |
| --- | --- |
| In-memory cache | Redis or another shared cache with TTL and eviction controls. |
| In-memory metrics | Prometheus/OpenTelemetry metrics exported to a monitoring backend. |
| Per-process rate-limit storage | Shared limiter storage such as Redis. |
| Stdout JSON logs | Centralized log aggregation with request correlation. |
| No conversation persistence | A durable conversation store and LangGraph checkpointer, if multi-turn state is required. |

