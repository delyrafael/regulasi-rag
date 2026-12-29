# regulasi-rag

Retrieval-augmented QnA over Indonesian consumer and data protection law, with a retrieval
evaluation that compares lexical, dense, hybrid and reranked search on labelled questions.

People ask in everyday Indonesian ("data saya bocor", "debt collector pinjol"), while the law
is written in statutory terms ("kegagalan Pelindungan Data Pribadi", "penagihan oleh PUJK").
The system finds the right article, answers in plain language, and cites the article for
every claim, or says the sources do not cover the question.

```text
$ regulasi-rag ask "Kalau data pribadi saya bocor, berapa lama perusahaan wajib memberi tahu saya?"
Berdasarkan sumber, Pengendali Data Pribadi wajib memberitahukan secara tertulis paling
lambat 3 x 24 (tiga kali dua puluh empat) jam kepada Subjek Data Pribadi dan lembaga apabila
terjadi kegagalan Pelindungan Data Pribadi [1]. Pemberitahuan tersebut minimal memuat data
pribadi yang terungkap, kapan dan bagaimana data tersebut terungkap, serta upaya penanganan
dan pemulihan yang dilakukan [1]. Dalam hal tertentu, perusahaan juga wajib memberitahukan
kepada masyarakat mengenai kegagalan tersebut [1].

*[1] UU 27/2022 Pasal 46
 [2] UU 27/2022 Pasal 30
 [3] UU 27/2022 Pasal 74
 [4] UU 27/2022 Pasal 41
 [5] UU 27/2022 Pasal 32
 [6] UU 27/2022 Pasal 67

biaya: $0.0004
```

## Corpus

Six regulations, 614 indexed units, downloaded from JDIH BPK (peraturan.bpk.go.id). Statutory
texts are not subject to copyright in Indonesia (UU 28/2014 on Copyright, Article 42), so the
PDFs are committed under [`data/raw/`](data/raw/).

| Regulation | Topic |
|---|---|
| UU 27/2022 | Personal data protection (PDP) |
| UU 8/1999 | Consumer protection |
| UU 11/2008, amended by UU 19/2016 and UU 1/2024 | Electronic information and transactions (ITE) |
| POJK 22/2023 | Consumer protection in the financial services sector |

## Pipeline

```text
PDF (OCR text layer)
 -> clean: drop letterhead, page numbers, decree codes, bottom-of-page catchwords;
           repair OCR in article headings ("Pasa722" -> Pasal 22, "Pasal2T" -> 27, "168" -> 16B)
 -> one unit per article (Pasal), body and explanation (Penjelasan) separately;
    long articles split on whole ayat or numbered items; chapter (BAB) kept as context
 -> BM25 (Sastrawi stemming, stopwords)  \
                                           > weighted RRF (BM25 x0.5) -> bge-reranker-v2-m3 (top 20)
 -> dense multilingual-e5-large (CPU)     /
 -> articles the question names ("Pasal 46 UU PDP") are looked up exactly and placed first
 -> one passage per article, top 6, numbered
 -> claude-haiku-5.5 via OpenRouter: answer only from sources, cite [n] per claim,
    fixed phrase when not covered; citations to missing sources are stripped
```

Amendments are resolved at article level: UU 1/2024's new Pasal 27A counts as Pasal 27A of
the ITE law, so a question about defamation online matches the current text whichever law
inserted it.

### Questions that name an article

Ranked search is weak on citations: article numbers are common tokens to BM25, and embeddings
barely separate one number from the next. So a question that names both a law and an article
is also looked up directly ([`citation.py`](src/regulasi_rag/citation.py)).

| 344 queries, one per article ("UU 27/2022 Pasal 46") | R@1 | R@5 |
|---|---|---|
| Hybrid, ranked search only | 0.49 | 0.73 |
| Hybrid with exact lookup | 1.00 | 1.00 |

The 1.00 is what a lookup should score on well-formed citations, not a sign of better ranking;
a test checks it for every article. A query that is only a citation also skips the reranker,
which cut median retrieval from 1.3 s to 0.03 s on CPU (12 queries). For an amended article
the current text is always included, and a long article keeps all its passages. A question that
names no law, or one outside the corpus, goes through ranked search unchanged, as do all 44
evaluation questions, so the results below are unaffected.

## Evaluation

40 questions written in everyday language, each labelled with the article(s) that answer it,
checked against the extracted text. They are split 20 dev / 20 test. Every tuning decision
(fusion weight, glossary entries) used the dev split only, and the glossary may contain only
words from dev questions or general vocabulary (a test enforces this). Four out-of-scope
questions (VAT rates, maternity leave, passports, speed limits) check that the system declines.

Metrics are at article level: recall@k is the share of questions whose labelled article
appears among the first k distinct articles retrieved; MRR@10 averages 1/rank of the first hit.

**Retrieval, multilingual-e5-large** ([`results/`](results/))

| Mode | dev R@1 | dev R@5 | dev MRR | test R@1 | test R@3 | test R@5 | test MRR |
|---|---|---|---|---|---|---|---|
| BM25 only | 0.35 | 0.85 | 0.56 | 0.45 | 0.60 | 0.75 | 0.55 |
| Dense only | 0.70 | 1.00 | 0.82 | 0.70 | 0.85 | 0.90 | 0.80 |
| Hybrid (weighted RRF) | 0.80 | 0.95 | 0.86 | 0.55 | 0.90 | 0.95 | 0.73 |
| Hybrid + glossary | 0.85 | 0.95 | 0.89 | 0.55 | 0.90 | 0.95 | 0.73 |
| **Hybrid + reranker** | 0.70 | 1.00 | 0.84 | **0.80** | **0.95** | **1.00** | **0.88** |

**Embedding model (test split)**

| Model | Size | Dense R@5 | Hybrid R@5 | Hybrid MRR |
|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 | 0.2 GB | 0.75 | 0.90 | 0.68 |
| paraphrase-multilingual-mpnet-base-v2 | 1.0 GB | 0.70 | 0.85 | 0.56 |
| multilingual-e5-large | 2.2 GB | 0.90 | 0.95 | 0.73 |

**Answers** (44 questions, `regulasi-rag eval --answers`, USD 0.05 in total including the judge)

| Check | Result |
|---|---|
| In-scope answers that cite a labelled article | 40 / 40 |
| In-scope questions answered (not declined) | 40 / 40 |
| Out-of-scope questions declined | 4 / 4 |
| Citations to a source that was not given | 0 |
| Claims judged supported by the cited source | 165 / 173 (0.95) |
| Answer latency, p50 / p95 (retrieval + LLM) | 3.9 s / 5.1 s |

### What the numbers say

- **The embedding model matters more than the fusion method.** With small multilingual
  models, BM25 beat dense search and hybrid was the clear win. With e5-large, dense alone
  is strong, and naive fusion with the weaker BM25 *lowered* recall@1 on the test split.
- **Dev and test disagree, and that is the honest result.** The fusion weight and the
  glossary improved dev but did nothing on test; the reranker lost on dev and won on test.
  At n=20 one question is 0.05, so differences under about 0.1 are within noise. The default
  (hybrid + reranker) was chosen for recall@5, which is what the answer step consumes, and
  that choice was made after seeing both splits, so the test numbers for it are not fully
  held out.
- **The glossary did not generalise.** It fixed the dev questions it was written from and
  none of the test questions. Mapping everyday words to statutory terms helped in the
  production system this project is modelled on (see the case study) because the mapping
  grew from thousands of real user questions; twenty is not enough.
- **The judge is imperfect in both directions.** Of the 8 flagged claims, some are real (an
  answer applied UU 8/1999's additional sanctions to an ITE offence; another dropped one of
  two conditions for deleting personal data), and some are judge errors (it flagged a
  sentence saying the sources do *not* settle a point, which its instructions exclude). The
  judge runs the same model with reasoning on, which is cheap but not independent.
- **The reranker is the slow part, and the safety net.** Tracing shows it takes about 1.4 s of
  the 3.9 s median answer; dense search takes 30 ms and BM25 under 1 ms. In a deliberately
  broken run (BM25 weight 5 instead of 0.5) hybrid recall@5 fell from 0.95 to 0.80 on test
  and the gate failed, while the reranked mode still passed.

## Regression gates and tracing

Quality is checked on every change, not only when the README is written.

- **Retrieval gate (CI, every push).** `regulasi-rag gate retrieval` re-runs the labelled
  questions on both splits and compares recall@5 and MRR@10 per mode with the committed
  baseline in [`results/`](results/). A drop larger than 0.05 (one question in twenty, to absorb
  ONNX rounding across CPUs) fails the build. No API key is needed; models are cached between
  runs.
- **Answer gate (on demand).** The `Answer evaluation` workflow runs `eval --answers` and then
  `regulasi-rag gate answers`, which holds the run to fixed floors: faithfulness at least 0.90,
  gold-article citation and answered-in-scope at least 0.95, every out-of-scope question
  declined, no invalid citations and no judge output that failed to parse. LLM output varies
  between runs, so these are floors rather than an exact baseline. It needs the
  `OPENROUTER_API_KEY` repository secret and costs about USD 0.05.
- **Tracing.** Every retrieval stage and LLM call is a span (`src/regulasi_rag/tracing.py`):
  latency, model, provider, prompt/completion/reasoning tokens, cost, finish reason and errors,
  grouped per question. `eval --answers` writes them to `results/traces/answers.jsonl` and a
  summary to [`results/answers-traces.md`](results/answers-traces.md); set
  `REGULASI_TRACE_FILE` to trace `ask` or the web UI too.

```text
$ regulasi-rag gate answers
| Check | baseline | current | delta | result |
|---|---|---|---|---|
| faithfulness >= 0.9 |  | 0.954 |  | ok |
| cites_a_gold_article >= 0.95 |  | 1.000 |  | ok |
| answered_in_scope >= 0.95 |  | 1.000 |  | ok |
| declined_out_of_scope >= 1.0 |  | 1.000 |  | ok |
| invalid_citations <= 0 |  | 0.000 |  | ok |
| judge_unparsed <= 0 |  | 0.000 |  | ok |

6/6 checks passed
```

| Span (44 questions) | p50 ms | p95 ms | tokens in | tokens out | cost $ |
|---|---|---|---|---|---|
| retrieve.bm25 | 0 | 1 | | | |
| retrieve.dense | 30 | 42 | | | |
| retrieve.rerank | 1439 | 2185 | | | |
| llm.chat[answer] | 2299 | 3455 | 148,438 | 15,082 | 0.0224 |
| llm.chat[judge] | 4601 | 5986 | 150,760 | 25,547 | 0.0278 |

## Lessons from building it

- **OCR layers break structure, not just words.** Article headings came out as "Pasa722",
  "Pasal2T", or "Pasal" with the number on the next line; inserted articles like 16B came
  out as "168"; one law's explanation section has no article headings in its text layer at
  all. Each fix is covered by a test, and a corpus test asserts every article from 1 to the
  last is present in each law.
- **Adaptive thinking can eat the whole budget.** On harder prompts the answer model spent
  all 600 output tokens reasoning and returned no text (`finish_reason: length`). Answering
  from given sources does not need it, so reasoning is off for answers and on for the judge.
- **A `.env` lookup should not climb directories.** `load_dotenv()` searches upward from the
  calling file, so a test meant to run without a key picked up the real one. The key is now
  read only from the working directory.

## Run it

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and, for answers, an OpenRouter key.
The first run downloads the embedding model (2.2 GB) and reranker (about 0.6 GB) into
`.cache/` and embeds the corpus on CPU (about 3 minutes).

```bash
uv sync
cp .env.example .env                 # set OPENROUTER_API_KEY
uv run regulasi-rag ask "Apakah bank boleh menawarkan kartu kredit lewat telepon tanpa izin saya?"
uv run regulasi-rag serve            # local web UI at http://127.0.0.1:8000
uv run regulasi-rag eval             # retrieval metrics, no key needed
uv run regulasi-rag eval --answers   # also answer + judge all 44 questions (about USD 0.05)
uv run regulasi-rag gate retrieval   # exit 1 if retrieval metrics fall below the baseline
uv run regulasi-rag gate answers     # exit 1 if the last answer run is below the floors
uv run regulasi-rag traces           # latency, tokens and cost per span of the last run
uv run regulasi-rag ingest           # rebuild data/units.jsonl from the PDFs
uv run pytest                        # offline tests, no network, no key
```

## Background

This is a public, open-data rebuild of a pattern I first shipped in production: a RAG help
assistant inside an enterprise ERP. That system's code is private; its architecture, the
decisions that mattered and what broke are written up in
[`docs/case-study.md`](docs/case-study.md).

## Limitations

- 20 test questions is a small benchmark; treat the comparisons as directional.
- The PDP law's explanation section is only partly parsed (its article headings are garbled),
  and one ITE explanation block is indexed without article numbers.
- The corpus is a snapshot. POJK 22/2023 was later partly amended, and Constitutional Court
  rulings on some ITE articles are not reflected.
- Answers explain what the law says. They are not legal advice.

Code: MIT. Regulation texts: public domain under Indonesian law, sourced from JDIH BPK.
