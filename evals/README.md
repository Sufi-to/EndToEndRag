# Benchmark

`questions.jsonl` holds 80 questions in everyday language: 60 the two laws answer, and 20 they
don't, from near misses (NIS2, the Digital Services Act) to sourdough. Each answerable question
lists the articles that answer it with a word-for-word quote from each. A test checks every quote
against the corpus.

Odd-numbered questions are the **dev** split, used to choose settings. Even-numbered ones are the
**test** split, used to report them. Direct article lookups are generated, with different articles
in each split. A result counts as a hit if any listed article is returned.

Latest results: [results/retrieval.md](results/retrieval.md), with every rank in
[results/retrieval.json](results/retrieval.json).

## How the design was chosen

All on the dev split: 30 questions and 28 lookups.

**1. The obvious design lost to plain vector search.** The first version used 1,500-character
chunks and Postgres's own `ts_rank`. On all 60 questions:

| | Hit@1 | Hit@5 |
| --- | --- | --- |
| Vector | 53% | 73% |
| Hybrid | 40% | 65% |
| Hybrid + rerank | 57% | 73% |

**2. Keyword ranking was the weak part.** With 400-character snippets, on dev:

| | Questions: Hit@5 | Lookups: Hit@5 |
| --- | --- | --- |
| `ts_rank` | 37% | 50% |
| BM25 | 57% | 93% |
| Vector | 70% | 36% |
| Vector + `ts_rank` + rerank | 80% | 82% |
| Vector + BM25 + rerank | 77% | **96%** |

On ordinary questions keyword search adds little once results are reranked. It earns its place on
lookups, where vector search barely works.

**3. Tried and rejected:**

- 40 candidates instead of 20: slower, no better.
- A larger reranker (MiniLM-L-12): twice as slow, slightly worse.
- Fusing the reranked order with the vector order again: Hit@5 rose from 77% to 80% on questions
  but fell from 96% to 57% on lookups.

**4. The relevance gate can't do much.** Reranker scores for answerable and unanswerable questions
overlap heavily. A threshold of 0 refused 90% of unanswerable dev questions but also 30% of
answerable ones. It is set to -10, which wrongly refuses none and stops only the clearly
off-topic ones. Refusing the rest is left to the model and the citation check.

## Read this before quoting the numbers

- **30 test questions is few.** One question is worth 3 points, and the confidence intervals of
  most rows overlap.
- The first run, before any tuning, printed results for all 60 questions, so the test split was
  not completely unseen. No setting was chosen from it.
- The questions and expected articles were drafted with AI assistance. The quotes are checked
  automatically; whether an unlisted article also answers a question is a human judgement.
- **Answers have not been benchmarked yet.** `run_answers.py` measures how often answers cite an
  expected article and how often unanswerable questions are refused. It needs a Gemini key.

## What still fails

Mostly vocabulary gaps between everyday and legal language: "red teaming" against "adversarial
testing", "DPIA" against "data protection impact assessment", "subcontractor" against "another
processor". Having a model rewrite the question in legal terms before searching is the next thing
to try.
