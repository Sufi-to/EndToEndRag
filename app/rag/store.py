"""Passage storage and both searches (vectors and BM25), all in Postgres."""

import hashlib
from dataclasses import dataclass

from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from app.rag.chunking import Passage
from app.rag.encoders import EMBEDDING_DIM, Embedder

Pool = AsyncConnectionPool[AsyncConnection[DictRow]]

# There is no vector index on purpose: for about 2,000 snippets an exact scan takes a few
# milliseconds and has perfect recall. HNSW would trade recall for speed we don't need.
SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS passages (
    id         text PRIMARY KEY,
    provision  text NOT NULL,
    citation   text NOT NULL,
    title      text NOT NULL,
    url        text NOT NULL,
    content    text NOT NULL
);
CREATE TABLE IF NOT EXISTS snippets (
    id         int PRIMARY KEY,
    passage_id text NOT NULL REFERENCES passages ON DELETE CASCADE,
    text       text NOT NULL,
    length     int NOT NULL DEFAULT 0,
    embedding  vector({EMBEDDING_DIM}) NOT NULL
);
CREATE TABLE IF NOT EXISTS postings (
    lexeme     text NOT NULL,
    snippet_id int NOT NULL REFERENCES snippets ON DELETE CASCADE,
    tf         int NOT NULL,
    PRIMARY KEY (lexeme, snippet_id)
);
CREATE TABLE IF NOT EXISTS corpus_meta (
    only_row boolean PRIMARY KEY DEFAULT true CHECK (only_row),
    version  text NOT NULL
);
"""

# to_tsvector does the tokenising, stemming and stop words.
BUILD_POSTINGS = """
INSERT INTO postings (lexeme, snippet_id, tf)
SELECT t.lexeme, s.id, cardinality(t.positions)
FROM snippets s, unnest(to_tsvector('english', s.text)) t
"""
SET_LENGTHS = """
UPDATE snippets SET length = p.total
FROM (SELECT snippet_id, sum(tf) AS total FROM postings GROUP BY snippet_id) p
WHERE p.snippet_id = snippets.id
"""

SELECT_HIT = """
SELECT ranked.score, s.id AS snippet_id, s.text AS snippet,
       p.id, p.provision, p.citation, p.title, p.url, p.content
FROM ranked JOIN snippets s ON s.id = ranked.id JOIN passages p ON p.id = s.passage_id
ORDER BY ranked.score DESC, s.id
"""

VECTOR_SQL = f"""
WITH ranked AS (
    SELECT id, 1 - (embedding <=> %(vector)s::vector) AS score
    FROM snippets ORDER BY embedding <=> %(vector)s::vector, id LIMIT %(limit)s
)
{SELECT_HIT}
"""

# BM25 with the usual k1 = 1.2 and b = 0.75. Postgres's own ts_rank ignores how rare a
# word is, which in legal text lets "shall" and "article" drown out the words that matter.
KEYWORD_SQL = f"""
WITH corpus AS (SELECT count(*)::float8 AS n, avg(length)::float8 AS avg_length FROM snippets),
matches AS (
    SELECT p.snippet_id, p.tf, count(*) OVER (PARTITION BY p.lexeme) AS df
    FROM postings p JOIN unnest(to_tsvector('english', %(text)s)) q USING (lexeme)
),
ranked AS (
    SELECT s.id, sum(
        ln(1 + (n - df + 0.5) / (df + 0.5))
        * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * s.length / avg_length))
    ) AS score
    FROM matches JOIN snippets s ON s.id = matches.snippet_id CROSS JOIN corpus
    GROUP BY s.id ORDER BY score DESC, s.id LIMIT %(limit)s
)
{SELECT_HIT}
"""


@dataclass(frozen=True)
class Hit:
    """A matching snippet, with the passage it belongs to."""

    passage: Passage
    snippet: str
    snippet_id: int
    score: float


def corpus_version(passages: list[Passage], embedding_model: str) -> str:
    digest = hashlib.sha256(embedding_model.encode())
    for passage in passages:
        digest.update("\0".join([passage.id, passage.url, *passage.snippets, ""]).encode())
    return digest.hexdigest()[:12]


def _vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(map(str, vector)) + "]"


def open_pool(database_url: str, max_size: int = 10) -> Pool:
    return AsyncConnectionPool(
        database_url,
        min_size=1,
        max_size=max_size,
        open=False,
        # These settings are required by the LangGraph checkpointer, which shares the pool.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )


class PassageStore:
    def __init__(self, pool: Pool):
        self._pool = pool

    async def version(self) -> str | None:
        """Version of the ingested corpus, or None if nothing has been ingested."""
        async with self._pool.connection() as conn:
            exists = await conn.execute("SELECT to_regclass('corpus_meta') AS t")
            row = await exists.fetchone()
            if row is None or row["t"] is None:
                return None
            row = await (await conn.execute("SELECT version FROM corpus_meta")).fetchone()
            return row["version"] if row else None

    async def ingest(self, passages: list[Passage], embedder: Embedder) -> bool:
        """Replace the stored corpus atomically. Returns False if it was already current."""
        version = corpus_version(passages, embedder.name)
        if await self.version() == version:
            return False
        snippets = [(p.id, text) for p in passages for text in p.snippets]
        vectors = embedder.embed_documents([text for _, text in snippets])
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(SCHEMA, prepare=False)  # several statements at once
            await cur.execute("DELETE FROM passages")
            await cur.executemany(
                "INSERT INTO passages (id, provision, citation, title, url, content) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                [(p.id, p.provision, p.citation, p.title, p.url, p.content) for p in passages],
            )
            await cur.executemany(
                "INSERT INTO snippets (id, passage_id, text, embedding) "
                "VALUES (%s, %s, %s, %s::vector)",
                [
                    (i, passage_id, text, _vector_literal(vector))
                    for i, ((passage_id, text), vector) in enumerate(
                        zip(snippets, vectors, strict=True)
                    )
                ],
            )
            await cur.execute(BUILD_POSTINGS)
            await cur.execute(SET_LENGTHS)
            await cur.execute(
                "INSERT INTO corpus_meta (version) VALUES (%s) "
                "ON CONFLICT (only_row) DO UPDATE SET version = excluded.version",
                (version,),
            )
        return True

    async def vector_search(self, vector: list[float], limit: int) -> list[Hit]:
        return await self._search(VECTOR_SQL, {"vector": _vector_literal(vector), "limit": limit})

    async def keyword_search(self, text: str, limit: int) -> list[Hit]:
        return await self._search(KEYWORD_SQL, {"text": text, "limit": limit})

    async def _search(self, sql: str, params: dict) -> list[Hit]:
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, params)).fetchall()
        return [
            Hit(
                score=float(row.pop("score")),
                snippet=row.pop("snippet"),
                snippet_id=row.pop("snippet_id"),
                passage=Passage(**row),
            )
            for row in rows
        ]
