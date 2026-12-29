"""Benchmark questions and the statistics shared by both benchmark scripts."""

import json
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
QUESTIONS = HERE / "questions.jsonl"
RESULTS = HERE / "results"


@dataclass(frozen=True)
class Evidence:
    provision: str
    quote: str


@dataclass(frozen=True)
class Question:
    id: str
    split: str  # "dev" is used to choose settings, "test" only to report them
    question: str
    evidence: tuple[Evidence, ...]  # empty when the corpus does not answer the question

    @property
    def expected(self) -> frozenset[str]:
        return frozenset(e.provision for e in self.evidence)

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        evidence = tuple(Evidence(**e) for e in raw.pop("evidence"))
        questions.append(Question(**raw, evidence=evidence))
    return questions


def mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def percentile(values: Sequence[float], percent: int) -> float:
    return statistics.quantiles(values, n=100, method="inclusive")[percent - 1]


def bootstrap_ci(values: Sequence[float], samples: int = 5000) -> tuple[float, float]:
    """95% confidence interval for the mean, resampling questions."""
    rng = random.Random(0)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples)]
