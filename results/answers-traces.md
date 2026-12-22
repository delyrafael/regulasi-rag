# Answer evaluation traces

44 questions, spans from `results/traces/answers.jsonl` (not committed).

| Span | n | errors | p50 ms | p95 ms | max ms | tokens in | tokens out | cost $ |
|---|---|---|---|---|---|---|---|---|
| answer | 44 | 0 | 3874 | 5097 | 6697 | 0 | 0 | 0.0000 |
| judge | 40 | 0 | 4601 | 5987 | 7092 | 0 | 0 | 0.0000 |
| llm.chat[answer] | 44 | 0 | 2299 | 3455 | 4187 | 148438 | 15082 | 0.0224 |
| llm.chat[judge] | 40 | 0 | 4601 | 5986 | 7092 | 150760 | 25547 | 0.0278 |
| question | 44 | 0 | 8215 | 10969 | 12684 | 0 | 0 | 0.0000 |
| retrieve | 88 | 0 | 790 | 1875 | 2508 | 0 | 0 | 0.0000 |
| retrieve.bm25 | 44 | 0 | 0 | 1 | 1 | 0 | 0 | 0.0000 |
| retrieve.dense | 44 | 0 | 30 | 42 | 42 | 0 | 0 | 0.0000 |
| retrieve.rerank | 44 | 0 | 1439 | 2185 | 2476 | 0 | 0 | 0.0000 |
