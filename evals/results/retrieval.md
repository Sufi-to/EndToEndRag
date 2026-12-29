Held-out test split, corpus `6c0c860d63a0`.

| Retrieval | Questions (30): Hit@1 | Hit@5 | Hit@8 (95% CI) | Article lookups (27): Hit@1 | Hit@8 | p50 latency |
| --- | --- | --- | --- | --- | --- | --- |
| vector | 57% | 77% | 80% (67%-93%) | 30% | 52% | 18 ms |
| keyword | 37% | 60% | 70% (53%-87%) | 56% | 85% | 6 ms |
| hybrid | 50% | 73% | 73% (57%-87%) | 52% | 81% | 27 ms |
| hybrid+rerank | 70% | 73% | 87% (73%-97%) | 78% | 89% | 285 ms |

Relevance gate at -10.0:

| Split | Unanswerable, refused | Answerable, wrongly refused |
| --- | --- | --- |
| dev | 20% | 0% |
| test | 40% | 0% |
