"""Checks on the committed corpus and benchmark questions, and on the EUR-Lex parser."""

import pytest

from app.rag.chunking import PASSAGE_CHARS, SNIPPET_CHARS, load_corpus, split_corpus
from app.rag.fetch import Regulation, parse
from app.security import check_input, mask_pii
from evals.common import load_questions

HTML = """
<div id="cpt_I"><div class="eli-subdivision" id="art_5">
  <p class="title-article-norm">Article 5</p>
  <div class="eli-title" id="art_5.tit_1"><p class="stitle-article-norm">Banned</p></div>
  <div class="norm"><span class="no-parag">1.  </span><div class="norm inline-element">
    <p class="norm inline-element">The following:</p>
    <div class="grid-container grid-list"><div class="list grid-list-column-1"><span>(a) </span>
      </div><div class="grid-list-column-2"><p class="norm">more than 10<span
      class="superscript">25</span>;</p></div></div>
    <p class="modref"><a href="x">\u25bcM1</a></p></div></div>
  <p class="norm">Second subparagraph.</p>
</div></div>
<div id="anx_II"><p class="title-annex-1">ANNEX II</p><p class="title-annex-2">Crimes</p>
  <p class="norm">Listed.</p></div>
"""


def test_parser():
    article, annex = parse(HTML, Regulation("AI Act", "0X", "x"))
    assert (article.key, article.title) == ("AI Act/article/5", "Banned")
    assert article.url.endswith("CELEX:0X#art_5")
    assert [(b.label, b.text) for b in article.blocks] == [
        ("1", "1. The following:\n(a) more than 10^25;"),
        ("1", "Second subparagraph."),
    ]
    assert (annex.key, annex.title) == ("AI Act/annex/II", "Crimes")
    assert [b.text for b in annex.blocks] == ["Listed."]


@pytest.fixture(scope="module")
def corpus():
    return {p.key: p for p in load_corpus()}


def test_corpus_is_complete(corpus):
    articles = [k for k in corpus if k.startswith("GDPR/article/")]
    assert articles == [f"GDPR/article/{n}" for n in range(1, 100)]
    assert {f"AI Act/article/{n}" for n in range(1, 114)} <= corpus.keys()
    assert "AI Act/article/75a" in corpus  # added by the July 2026 amendment
    assert all(p.blocks for p in corpus.values())
    assert "greater than 10^25" in corpus["AI Act/article/51"].blocks[1].text


def test_passages_and_snippets_fit_and_ids_are_unique(corpus):
    passages = split_corpus(corpus.values())
    assert max(len(p.content) for p in passages) <= PASSAGE_CHARS
    assert len({p.id for p in passages}) == len(passages)
    longest = max(len(s) - len(p.heading) - 1 for p in passages for s in p.snippets)
    assert longest <= SNIPPET_CHARS


def test_pii_masking_leaves_the_law_intact(corpus):
    changed = [k for k, p in corpus.items() for b in p.blocks if mask_pii(b.text)[1]]
    assert changed == []


def test_every_benchmark_answer_is_backed_by_a_verbatim_quote(corpus):
    questions = load_questions()
    assert len({q.question for q in questions}) == len(questions)
    wrong = [
        (q.id, e.provision, e.quote)
        for q in questions
        for e in q.evidence
        if e.quote not in "\n".join(b.text for b in corpus[e.provision].blocks)
    ]
    assert wrong == []


def test_security_filter_passes_every_benchmark_question():
    assert [
        q.id for q in load_questions() if check_input(q.question) != (True, q.question, [])
    ] == []
