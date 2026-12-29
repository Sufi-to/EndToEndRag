import pytest

from app.rag.chunking import Block, Provision, split_provision
from app.rag.retriever import Mode, Retriever, fuse
from app.rag.store import corpus_version

from .conftest import HashEmbedder, make_hit


def provision(*blocks: tuple[str, str]) -> Provision:
    return Provision("GDPR", "article", "33", "Breach", "u", tuple(Block(*b) for b in blocks))


def test_short_paragraphs_are_packed_and_cited_as_a_range():
    [passage] = split_provision(provision(("1", "One."), ("2", "Two.")))
    assert passage.citation == "GDPR, Article 33(1)-(2)"
    assert passage.snippets == ["GDPR, Article 33(1)-(2): Breach\nOne.\nTwo."]


def test_passages_split_between_paragraphs_when_possible():
    passages = split_provision(provision(("1", "a" * 60), ("2", "b" * 60)), max_chars=100)
    assert [p.citation for p in passages] == ["GDPR, Article 33(1)", "GDPR, Article 33(2)"]
    assert len({p.id for p in passages}) == 2


@pytest.mark.parametrize("separator", ["\n", " "])
def test_long_paragraph_is_split_without_losing_text(separator):
    text = separator.join(f"({i}) point number {i} of a long list" for i in range(50))
    passages = split_provision(provision(("1", text)), max_chars=200)
    assert all(len(p.content) <= 200 for p in passages)
    assert " ".join(" ".join(p.content for p in passages).split()) == " ".join(text.split())


def test_provision_round_trips_through_json():
    original = provision(("1", "Émile"))
    assert Provision.from_json(original.to_json()) == original


def test_fusion_prefers_what_both_searches_found():
    a, b, c = (make_hit(n) for n in "123")
    assert fuse([[a, b], [c, b]])[0].passage == b.passage


class StubStore:
    def __init__(self, vector, keyword):
        self.vector, self.keyword = vector, keyword

    async def vector_search(self, vector, limit):
        return self.vector[:limit]

    async def keyword_search(self, text, limit):
        return self.keyword[:limit]


class LengthReranker:
    def score(self, query, texts):
        return [float(len(t)) for t in texts]


@pytest.mark.parametrize(
    ("mode", "first"), [(Mode.VECTOR, "1"), (Mode.KEYWORD, "2"), (Mode.RERANKED, "3")]
)
async def test_retrieval_modes(mode, first):
    one, two = make_hit("1"), make_hit("2")
    three = make_hit("3", "the longest passage of them all, so it wins")
    retriever = Retriever(StubStore([one, three], [two, three]), HashEmbedder(), LengthReranker())
    hits = await retriever.search("q", limit=1, mode=mode)
    assert [h.passage.provision for h in hits] == [f"AI Act/article/{first}"]


async def test_each_passage_is_returned_once():
    one, two = make_hit("1"), make_hit("2")
    retriever = Retriever(StubStore([one, one, two], []), HashEmbedder(), LengthReranker())
    hits = await retriever.search("q", mode=Mode.VECTOR)
    assert [h.passage.id for h in hits] == [one.passage.id, two.passage.id]


async def test_nothing_found():
    retriever = Retriever(StubStore([], []), HashEmbedder(), LengthReranker())
    assert await retriever.search("q") == []


def test_corpus_version_changes_with_text_and_model():
    one, two = [make_hit(content="a").passage], [make_hit(content="b").passage]
    versions = {corpus_version(one, "m"), corpus_version(two, "m"), corpus_version(one, "n")}
    assert len(versions) == 3
