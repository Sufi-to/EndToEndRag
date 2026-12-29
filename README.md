# EndToEndRag

Ask questions about the **EU AI Act** and the **GDPR** in plain English and get answers that
cite the exact article. If the law doesn't support an answer, it says so instead of guessing.

It uses the AI Act **as amended in July 2026**, which a language model on its own is likely to
get wrong: new banned practices, new articles, and later deadlines for high-risk systems.

![CI](https://github.com/Sufi-to/EndToEndRag/actions/workflows/ci.yml/badge.svg)

## Results

Measured on 30 held-out questions and 27 direct article lookups ("What does Article 17 of the
GDPR say?") that were not used to choose any setting:

| Retrieval | Questions: Hit@1 | Hit@8 | Lookups: Hit@1 | Hit@8 | Median latency |
| --- | --- | --- | --- | --- | --- |
| Vector only | 57% | 80% | 30% | 52% | 18 ms |
| BM25 keyword only | 37% | 70% | 56% | 85% | 6 ms |
| Hybrid | 50% | 73% | 52% | 81% | 27 ms |
| **Hybrid + reranking** | **70%** | **87%** | **78%** | **89%** | 285 ms |

Hit@8 is how often the right article is among the eight passages the model reads. With 30
questions the 95% interval on that 87% is 73-97%, so treat small gaps as noise. The clear win is
on lookups, which vector search alone handles badly.

**What didn't work:** my first version was worse than plain vector search. Postgres's built-in
text ranking ignores how rare a word is, and in legal text that is fatal. Replacing it with BM25
and searching shorter snippets fixed it. The [benchmark notes](evals/README.md) have the numbers,
the failures that remain, and what has not been measured yet.

## Run it

You need Docker. Everything except the chat answers works without an API key.

```bash
cp .env.example .env     # add a Gemini key to enable chat
docker compose up --build
```

Open <http://localhost:8000>, or search without a key:

```bash
curl 'http://localhost:8000/search?q=social+scoring&limit=3'
```

The first start takes about a minute while the documents are embedded.

## How it works

```mermaid
flowchart LR
    Q[Question] --> S[Mask personal data,<br>block injection]
    S --> C[Rewrite follow-up as<br>a standalone question]
    C --> K{Cached?}
    K -- yes --> A[Answer + sources]
    K -- no --> R[Vector + BM25 search,<br>rerank]
    R --> G[Gemini, with<br>a fallback model]
    G --> V{Cites a passage<br>it was given?}
    V -- yes --> A
    V -- no --> X[Refuse]
```

| Decision | Why |
| --- | --- |
| Search 400-character snippets, but give the model the 1,500-character passage around them | Short snippets match better; the model still needs context |
| Postgres for vectors, BM25 and conversations | One service to run. About 2,000 snippets need no vector index, so search is exact |
| Local embedding and reranking models | No cost per search, and anyone can rerun the benchmark without a key |
| Discard answers without a valid citation | A prompt can ask for citations; only code can require them |
| Answer from the rewritten question alone, never the chat history | Makes it safe to share cached answers between conversations |

[ARCHITECTURE.md](ARCHITECTURE.md) covers the details, failure handling and scaling limits.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /chat` | `{"message": "...", "thread_id": "<uuid>"}`. Leave out `thread_id` to start a conversation, then send back the one you receive |
| `GET /search?q=...` | The passages the model would see |
| `GET /health`, `/metrics`, `/cache/stats` | Operations |
| `GET /docs` | OpenAPI |

`/chat` returns `400` if the message is blocked, `429` if rate limited, and `503` if the models
are down or the daily call limit is reached.

## Develop

You need [uv](https://docs.astral.sh/uv/) and a Postgres with pgvector (`docker compose up db`).

```bash
uv sync --all-groups
uv run python -m app.rag.ingest
uv run uvicorn app.main:app --reload

uv run pytest                          # no network or keys needed
TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres uv run pytest
uv run python -m evals.run_retrieval   # the table above
uv run python -m evals.run_answers     # end-to-end; needs a Gemini key
```

Don't point `TEST_DATABASE_URL` at `ragdb`: those tests drop and recreate the document tables.

## Known limits

- Plain questions that share no words with the law still get missed. "Do providers of the most
  powerful AI models have to do red teaming?" is one: the text says "adversarial testing".
- Answer quality has not been benchmarked yet, only retrieval. The script is ready.
- Recitals (the law's explanatory introduction) are not included.
- Cache, metrics, rate limits and the daily cap are kept per process.
- Injection and personal-data filters are pattern-based and will miss some cases.
- This is not legal advice.

## Licence

Code: [MIT](LICENSE). Legal texts: © European Union, [EUR-Lex](https://eur-lex.europa.eu),
reused under the Commission's reuse policy. Only the versions published in the Official Journal
are authentic.
