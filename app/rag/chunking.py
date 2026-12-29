"""Corpus records and article-aware splitting."""

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus"

# Passages are what the model reads and cites. Snippets are what gets searched: short
# enough that one legal point is not averaged away among its neighbours. Both sizes come
# from the experiments in evals/README.md.
PASSAGE_CHARS = 1500
SNIPPET_CHARS = 400


@dataclass(frozen=True)
class Block:
    """One numbered paragraph, or one point of a long list."""

    label: str
    text: str


@dataclass(frozen=True)
class Provision:
    """An article or annex, as stored in data/corpus/*.jsonl."""

    doc: str
    kind: str  # "article" or "annex"
    number: str
    title: str
    url: str
    blocks: tuple[Block, ...]

    @property
    def key(self) -> str:
        return f"{self.doc}/{self.kind}/{self.number}"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "Provision":
        raw = json.loads(line)
        return cls(**{**raw, "blocks": tuple(Block(**b) for b in raw["blocks"])})


@dataclass(frozen=True)
class Passage:
    id: str
    provision: str  # Provision.key
    citation: str
    title: str
    url: str
    content: str

    @property
    def heading(self) -> str:
        return f"{self.citation}: {self.title}" if self.title else self.citation

    @property
    def snippets(self) -> list[str]:
        """Each carries the heading, since a paragraph alone often never names its subject."""
        return [f"{self.heading}\n{t}" for t in _split_long(self.content, SNIPPET_CHARS)]


def load_corpus(directory: Path = CORPUS_DIR) -> list[Provision]:
    files = sorted(directory.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No corpus in {directory}; run `python -m app.rag.fetch`")
    return [
        Provision.from_json(line)
        for path in files
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _split_long(text: str, limit: int) -> Iterator[str]:
    """Split an over-long block at line, then sentence, then word boundaries."""
    current = ""
    for piece in re.split(r"(?<=\n)|(?<=[.;:] )", text):
        while len(piece) > limit:
            if current.strip():
                yield current.strip()
                current = ""
            cut = piece.rfind(" ", 1, limit)
            cut = cut if cut > 0 else limit
            yield piece[:cut].strip()
            piece = piece[cut:].lstrip()
        if current and len(current) + len(piece) > limit:
            yield current.strip()
            current = ""
        current += piece
    if current.strip():
        yield current.strip()


def _citation(provision: Provision, labels: list[str]) -> str:
    base = f"{provision.doc}, {provision.kind.capitalize()} {provision.number}"
    labels = [label for label in labels if label]
    if not labels:
        return base
    if labels[0] == labels[-1]:
        return f"{base}({labels[0]})"
    return f"{base}({labels[0]})-({labels[-1]})"


def split_provision(provision: Provision, max_chars: int = PASSAGE_CHARS) -> list[Passage]:
    """Pack whole paragraphs together up to max_chars; never cross an article boundary."""
    groups: list[list[Block]] = []
    size = 0
    for block in provision.blocks:
        for text in _split_long(block.text, max_chars):
            if not groups or size + len(text) > max_chars:
                groups.append([])
                size = 0
            groups[-1].append(Block(block.label, text))
            size += len(text) + 1
    return [
        Passage(
            id=f"{provision.key}#{i}",
            provision=provision.key,
            citation=_citation(provision, [b.label for b in group]),
            title=provision.title,
            url=provision.url,
            content="\n".join(b.text for b in group),
        )
        for i, group in enumerate(groups)
    ]


def split_corpus(provisions: Iterable[Provision]) -> list[Passage]:
    return [passage for provision in provisions for passage in split_provision(provision)]
