"""End-to-end benchmark. Needs an ingested database and GEMINI_API_KEY; costs a little.

python -m evals.run_answers
"""

import asyncio
import json
import sys
import time
import uuid
from typing import Any

from dotenv import load_dotenv

from app.agent import LLMUnavailableError
from app.config import get_settings
from app.main import build_services
from evals.common import RESULTS, load_questions, mean, percentile


async def run() -> dict[str, Any]:
    settings = get_settings()
    if settings.gemini_api_key is None:
        sys.exit("GEMINI_API_KEY is not set")
    rows: list[dict[str, Any]] = []
    async with build_services(settings) as services:
        for q in load_questions():
            started = time.perf_counter()
            try:
                result = await services.agent.ask(q.question, str(uuid.uuid4()))
            except LLMUnavailableError:
                rows.append({"id": q.id, "error": True})
                print("!", end="", flush=True)
                continue
            cited = {s["provision"] for s in result["sources"]}
            rows.append(
                {
                    "id": q.id,
                    "answerable": q.answerable,
                    "refused": result["refused"],
                    "expected": sorted(q.expected),
                    "cited": sorted(cited),
                    "answer": result["answer"],
                    "model_used": result["model_used"],
                    "tokens": result["input_tokens"] + result["output_tokens"],
                    "ms": round((time.perf_counter() - started) * 1000),
                }
            )
            print(".", end="", flush=True)
        version = services.corpus_version
    print()

    done = [r for r in rows if "error" not in r]
    if len(done) < 2:
        sys.exit("The model could not be reached")
    answerable = [r for r in done if r["answerable"]]
    answered = [r for r in answerable if not r["refused"]]
    return {
        "corpus_version": version,
        "primary_model": settings.primary_model,
        "questions": len(rows),
        "failed_calls": len(rows) - len(done),
        "answerable_answered": mean([not r["refused"] for r in answerable]),
        "answered_citing_expected_article": mean(
            [bool(set(r["cited"]) & set(r["expected"])) for r in answered]
        ),
        "unanswerable_refused": mean([r["refused"] for r in done if not r["answerable"]]),
        "p50_ms": percentile([r["ms"] for r in done], 50),
        "p95_ms": percentile([r["ms"] for r in done], 95),
        "mean_tokens": mean([r["tokens"] for r in done]),
        "rows": rows,
    }


def main() -> None:
    load_dotenv()
    report = asyncio.run(run())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "answers.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
