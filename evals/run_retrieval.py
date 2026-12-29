"""Retrieval benchmark. Needs an ingested database, but no API key.

python -m evals.run_retrieval                  # run and write evals/results/
python -m evals.run_retrieval --min-hit8 0.7   # also fail below a floor (used in CI)
"""

import argparse
import asyncio
import json
import sys
import time
from typing import Any

from app.config import get_settings
from app.rag.encoders import FastEmbedder, FastReranker
from app.rag.retriever import Mode, Retriever
from app.rag.store import PassageStore, open_pool
from evals.common import (
    RESULTS,
    Evidence,
    Question,
    bootstrap_ci,
    load_questions,
    mean,
    percentile,
)

DEPTH = 10


def lookups(split: str) -> list[Question]:
    """Direct article lookups. The test ones use different articles from the dev ones."""
    offset = {"dev": 0, "test": 3}[split]
    numbers = [("GDPR", n) for n in range(5 + offset, 99, 7)]
    numbers += [("AI Act", n) for n in range(4 + offset, 113, 8)]
    return [
        Question(
            id=f"{doc} {n}",
            split=split,
            question=f"What does Article {n} of the {doc} say?",
            evidence=(Evidence(f"{doc}/article/{n}", ""),),
        )
        for doc, n in numbers
    ]


def first_correct_rank(retrieved: list[str], expected: frozenset[str]) -> int | None:
    return next((i for i, p in enumerate(retrieved, 1) if p in expected), None)


async def score(retriever: Retriever, questions: list[Question], mode: Mode) -> dict[str, Any]:
    ranks: list[int | None] = []
    ms = []
    for q in questions:
        started = time.perf_counter()
        hits = await retriever.search(q.question, DEPTH, mode)
        ms.append((time.perf_counter() - started) * 1000)
        ranks.append(first_correct_rank([h.passage.provision for h in hits], q.expected))

    def hit(k: int) -> list[float]:
        return [float(r is not None and r <= k) for r in ranks]

    return {
        "n": len(questions),
        "hit@1": mean(hit(1)),
        "hit@3": mean(hit(3)),
        "hit@5": mean(hit(5)),
        "hit@8": mean(hit(8)),
        "hit@8_ci95": bootstrap_ci(hit(8)),
        "mrr@10": mean([1 / r if r else 0.0 for r in ranks]),
        "p50_ms": percentile(ms, 50),
        "p95_ms": percentile(ms, 95),
        "ranks": {q.id: r for q, r in zip(questions, ranks, strict=True)},
    }


def gate_rates(scores: list[tuple[Question, float]], threshold: float) -> dict[str, float]:
    """How the relevance gate treats answerable and unanswerable questions."""
    return {
        "unanswerable_refused": mean([s < threshold for q, s in scores if not q.answerable]),
        "answerable_wrongly_refused": mean([s < threshold for q, s in scores if q.answerable]),
    }


async def run() -> dict[str, Any]:
    settings = get_settings()
    questions = load_questions()
    async with open_pool(settings.database_url.get_secret_value()) as pool:
        store = PassageStore(pool)
        retriever = Retriever(
            store,
            FastEmbedder(settings.embedding_model, settings.model_cache_dir),
            FastReranker(settings.reranker_model, settings.model_cache_dir),
            settings.candidates,
        )
        await retriever.search("warm up")
        report: dict[str, Any] = {"corpus_version": await store.version()}
        for split in ("dev", "test"):
            answerable = [q for q in questions if q.split == split and q.answerable]
            report[split] = {
                "questions": {m: await score(retriever, answerable, m) for m in Mode},
                "lookups": {m: await score(retriever, lookups(split), m) for m in Mode},
            }
        top = [(q, (await retriever.search(q.question, 1))[0].score) for q in questions]

    report["gate"] = {"threshold": settings.min_relevance}
    for split in ("dev", "test"):
        in_split = [(q, s) for q, s in top if q.split == split]
        report["gate"][split] = gate_rates(in_split, settings.min_relevance)
    report["top_scores"] = {q.id: round(s, 2) for q, s in top}
    return report


def to_markdown(report: dict[str, Any]) -> str:
    questions, lookup = report["test"]["questions"], report["test"]["lookups"]
    n_questions, n_lookups = questions[Mode.VECTOR]["n"], lookup[Mode.VECTOR]["n"]
    lines = [
        f"Held-out test split, corpus `{report['corpus_version']}`.",
        "",
        f"| Retrieval | Questions ({n_questions}): Hit@1 | Hit@5 | Hit@8 (95% CI) "
        f"| Article lookups ({n_lookups}): Hit@1 | Hit@8 | p50 latency |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for mode in Mode:
        q, k = questions[mode], lookup[mode]
        low, high = q["hit@8_ci95"]
        lines.append(
            f"| {mode} | {q['hit@1']:.0%} | {q['hit@5']:.0%} "
            f"| {q['hit@8']:.0%} ({low:.0%}-{high:.0%}) "
            f"| {k['hit@1']:.0%} | {k['hit@8']:.0%} | {q['p50_ms']:.0f} ms |"
        )
    gate = report["gate"]
    lines += [
        "",
        f"Relevance gate at {gate['threshold']}:",
        "",
        "| Split | Unanswerable, refused | Answerable, wrongly refused |",
        "| --- | --- | --- |",
    ]
    lines += [
        f"| {split} | {gate[split]['unanswerable_refused']:.0%} "
        f"| {gate[split]['answerable_wrongly_refused']:.0%} |"
        for split in ("dev", "test")
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-hit8", type=float, help="fail if hybrid+rerank Hit@8 is lower")
    args = parser.parse_args()
    report = asyncio.run(run())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "retrieval.json").write_text(json.dumps(report, indent=2) + "\n")
    (RESULTS / "retrieval.md").write_text(to_markdown(report))
    print(to_markdown(report))
    # The floor covers all answerable questions: one of 30 is worth 3 points.
    hit8 = mean([report[s]["questions"][Mode.RERANKED]["hit@8"] for s in ("dev", "test")])
    if args.min_hit8 is not None and hit8 < args.min_hit8:
        sys.exit(f"Hit@8 {hit8:.1%} is below the floor of {args.min_hit8:.1%}")


if __name__ == "__main__":
    main()
