# Architecture

## Components

| Module | Responsibility |
| --- | --- |
| `app/main.py` | HTTP routes, startup, status codes |
| `app/agent.py` | The LangGraph question-answering flow, model fallback, citation check, daily budget |
| `app/security.py` | Injection patterns, personal-data masking, output filter |
| `app/rag/fetch.py` | Downloads the consolidated laws and parses them into `data/corpus/*.jsonl` |
| `app/rag/chunking.py` | Splits articles into passages (read and cited) and snippets (searched) |
| `app/rag/store.py` | Postgres schema, ingestion, vector search, BM25 |
| `app/rag/retriever.py` | Rank fusion, reranking, one result per passage |
| `app/rag/encoders.py` | Local ONNX embedding and reranking models |
| `app/cache.py`, `app/monitoring.py` | Answer cache; JSON logs and metrics |
| `evals/` | Benchmark questions and scripts |

## A chat request

1. **Validate and rate limit** per client IP.
2. **Check the input.** Suspected injection returns `400`. Personal data is masked here, before
   anything is logged, traced, stored or sent to a model.
3. **Condense.** With earlier turns, a model rewrites the message as a standalone question.
4. **Cache lookup** by standalone question, corpus version and model.
5. **Retrieve.** Vector and BM25 search each return 20 snippets. Their ranks are fused, the best
   20 are reranked, and the top 8 distinct passages are kept. If even the best scores below
   `MIN_RELEVANCE`, the question is refused without calling a model.
6. **Generate** with the primary model, then the fallback if that fails.
7. **Check citations.** Markers that match no passage are removed. If none are left, the answer
   is replaced by a refusal.
8. **Finish.** The turn is cached and added to the conversation.

## Data

`data/corpus/*.jsonl` is committed, so builds are reproducible and don't depend on EUR-Lex.
Ingestion replaces everything in one transaction and does nothing if the corpus version (a hash
of the text and the embedding model) is already stored.

There is deliberately no vector index. An exact scan over about 2,000 snippets takes a few
milliseconds and cannot miss results. Past roughly 100,000 snippets, add HNSW and measure the
recall it costs.

BM25 is computed in SQL from a postings table because Postgres's `ts_rank` has no notion of word
rarity. Postgres still does the tokenising and stemming.

## Failure handling

| Failure | Result |
| --- | --- |
| Primary model fails | Fallback model answers |
| Both fail, or no key is set | `503`, counted as an error, not cached, not added to the conversation |
| Daily call limit reached | `503`; cached answers and `/search` keep working |
| Database down | `/health` returns `503` |
| Corpus not ingested | The app refuses to start and says which command to run |

Provider error messages can repeat the prompt, so only the error type is logged.

## Security

- The model has no tools and sees only public legal text and the user's own question, so a
  successful injection can at worst produce a bad answer for the person who attempted it.
- Knowing a `thread_id` is enough to continue that conversation. Ids must be UUIDs and are random
  by default. Add authentication before storing anything sensitive.
- The chat page inserts model output as text, never as HTML.
- `/search` takes its query in the URL, which web servers usually log. It is not masked.
- Behind a proxy, start uvicorn with `--proxy-headers` and `--forwarded-allow-ips`. Otherwise
  all visitors share one rate limit.

## Scaling

The cache, metrics, rate limits and daily budget live in memory. With more than one replica, move
them to Redis and export metrics to Prometheus. Conversations are already in Postgres, but nothing
deletes old ones yet. Reranking is the slowest retrieval step (about 270 ms on 4 CPU cores).
