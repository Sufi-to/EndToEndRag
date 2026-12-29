# Changelog

## 2.0.0 (unreleased)

The project becomes an actual RAG system. Version 1 had no documents, search or citations.

### Added

- **Retrieval over the EU AI Act (as amended in July 2026) and the GDPR**: 232 articles and
  annexes, parsed from the official consolidated texts and committed under `data/corpus/`.
- Hybrid search: local embeddings in pgvector plus BM25 in Postgres, rank fusion, and a local
  reranker.
- Answers with numbered citations linking to EUR-Lex. Answers without a valid citation are
  replaced by a refusal.
- Real conversations: `thread_id` now continues a stored conversation, and follow-up questions are
  rewritten as standalone ones before searching.
- An 80-question benchmark with word-for-word evidence, a retrieval report, and a script for
  end-to-end answers.
- A chat page at `/` and a `/search` endpoint that needs no API key.
- A daily limit on model calls, so a public demo can't run up a bill.
- Dockerfile, Docker Compose, GitHub Actions (lint, types, tests, benchmark, image build), and an
  MIT licence.

### Fixed

| Problem in version 1 | Now |
| --- | --- |
| Raw personal data was sent to LangSmith, because tracing started before masking | Masked first; a test inspects the traces |
| After an outage, the apology message was cached and served for five minutes | Failures are never cached |
| Outages returned `200` and counted as zero errors | They return `503` and count as errors |
| Model calls blocked the server: four 1-second requests took 4 seconds | Fully asynchronous |
| The fallback was the same model as the primary, and `MAX_RETRIES=1` turned it off | A different model, always tried |
| The injection filter blocked "What is a system prompt?" but allowed "Ignore the previous instructions" | Both handled, with tests in each direction |
| `(555) 123-4567`, `+32 470 12 34 56` and IBANs were not masked | Masked. Cards and IBANs are checksummed, and nothing in either law is masked by mistake |
| Any answer containing "password is" was blocked | Only text shaped like a real API key is redacted |
| `security_notes` never reached the client | Returned |
| The cache could grow without limit | Limited to 1,000 entries |
| 3 of 6 tests failed on a fresh clone; the rest were print scripts | 94 tests, including real Postgres |

### Changed (breaking)

- Postgres with pgvector is required. Run `python -m app.rag.ingest` once.
- `thread_id` must be a UUID and is random by default. Version 1 defaulted to `"default"`, which
  would have merged strangers' conversations.
- `message` is limited to 2,000 characters (was 10,000).
- `/metrics` returns rates as numbers rather than strings, real token counts instead of estimates,
  and p50/p95 latency instead of the average. `/cache/stats` also returns its rate as a number.
- `MAX_RETRIES` was removed. LangSmith is optional and off by default.

### Removed

- The hello-world `main.py` and blocks of commented-out demo code.

### Not done yet

- Answers have only been tested with a stand-in model, not with Gemini.
- There is no public deployment.
