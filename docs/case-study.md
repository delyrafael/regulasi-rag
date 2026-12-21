# Case study: a RAG help assistant inside an enterprise broadcast ERP

A write-up of a production retrieval-augmented QnA system I designed and built as the AI
engineer on the project. The code belongs to my employer and is private, so this repository
holds the architecture, the decisions and what went wrong, not the source. Product and client
names are left out.

**Role:** AI engineer, end to end: retrieval, answering, ingestion, evaluation, API, deployment.
**Stack:** Python, FastAPI, PostgreSQL + pgvector, pg_trgm, BGE embeddings and reranker on
CPU, Redis, an OpenAI-compatible LLM fallback chain, Docker.

## The problem

The company sells an ERP for TV and radio broadcasters: one product for sales, airtime
booking, scheduling and billing, and one for content and media management, each in a web and
a desktop edition. Its user manuals run to roughly 80,000 lines across four books. New sales
staff could not find answers in them: they ask in Indonesian, in everyday words ("how do I
put an ad on air", "invoice after it airs"), while the manual is in English and uses screen
names ("Spot Booking Matrix", "Airtime Invoice").

Goal: a chat assistant embedded in the application that answers from the manual, cites the
page it used, and opens the screen the answer is about.

## Architecture

```text
question (id/en) -> conversation context: rewrite a follow-up into a standalone question
                 -> query rewriter: Indonesian -> English variants + glossary terms
                 -> four retrieval channels
                      dense      pgvector, bge-large-en-v1.5 (1024-d)
                      sparse     pg_trgm keyword search
                      title      a page the question names is always found
                      glossary   everyday words mapped to manual terms
                 -> filter by product (sales vs content) and edition (web vs desktop)
                 -> reciprocal rank fusion (k = 60) -> bge-reranker-large -> top-k pages
                 -> grounded prompt: every factual sentence carries a source number
                 -> response validation: blocks prompt leaks, echoed text, empty answers
                 -> LLM fallback chain across five providers, wall-clock deadline per call
answer + citations + app_pages (deep links to the screens the answer describes)
```

The service is split into three modules (ingestion, retrieval, answering), each with domain,
application and adapter layers. Its four HTTP routes are a published contract with a test
that fails if any route moves, because the chat widget is embedded in products this
repository does not control.

## Decisions that mattered

**Chunk per manual page, not per fixed token window.** The first index cut text into
windows, so a citation pointed at a fragment the user could not find. Chunking on the
manual's own page structure made each citation a page path (`Sales > Purchase Order >
Addition`) and kept short pages that the window chunker had dropped.

**A glossary channel for the vocabulary gap.** Dense retrieval alone could not connect
"sudah tayang" (already aired) to the manual's "Airtime Invoice". A small, reviewed mapping
from everyday sales words to manual terms feeds an extra search variant, the title search and
the rerank query. New entries are added when real users ask in words the manual does not use.

**Filter before rerank, by what each page describes.** Questions about the sales product kept
pulling look-alike pages from the content product. Filtering on the folder a page came from
was not enough, because some sales pages sit in shared folders, so the filter now uses the
product each page describes, and runs before the reranker sees anything.

**A grounded prompt mode.** The original prompt explained the domain to the model ("BMS means
Broadcast Management System"). That let it answer some questions without reading a single
retrieved page, so weak retrieval looked like a good answer. The grounded mode tells the
model nothing about the product, requires a source number on every factual sentence, and
names what is missing when the context does not cover the question. A thin answer now points
at retrieval instead of hiding it.

**Ask before guessing.** "How do I add a PO?" has two valid answers, because the product has
two kinds of purchase order. The assistant now asks which one is meant (and accepts a bare
"1" or "2" as the reply) instead of blending both procedures.

## What broke in production, and the fixes

- **Blank replies with no error.** One provider occasionally returned an empty completion;
  it reached the user as an empty bubble and was logged nowhere. An empty answer now raises,
  so the fallback chain moves to the next provider.
- **A self-hosted reasoning model used its whole token budget thinking.** The OpenAI-compatible
  adapter gained a per-provider `extra_body` setting to switch reasoning off.
- **Prompt leaks and dictation.** Users asked it to "print everything above" or to repeat a
  sentence verbatim. Response validation now withholds answers that echo the system prompt or
  the user's dictated text, and anonymous callers are rate-limited per IP.
- **Procedure steps merged or misnumbered.** The model sometimes fused steps or wrote "see
  step 4" inside step 4. Post-processing fixes step references that point at themselves or
  backwards, and splits run-on list items.
- **A cold rebuild failed.** `sentence-transformers` allowed any `huggingface-hub`, the newest
  needed a different httpx major, and the image had only ever built from cache. Pinned, and
  the embedding models are now loaded offline from a mounted folder.

## Evaluation

- **Answer evaluation:** 130 questions (50 sales-product, 30 scenario-based, 50
  content-product), scored on expected keywords and the system label: 124 of 130 passed
  (95.4%), average latency about 1.2 s with caching. The 6 failures were 4 provider timeouts
  and 2 thin retrievals. Lesson: a keyword score is lenient, which is part of why the grounded
  mode was added.
- **Retrieval probe:** a fixed set of real user questions, each with the manual pages that
  must reach the context, run after every retrieval change. All 27 pass on the deployed
  server.
- **Offline suite:** 138 tests with the ML stack stubbed, so they run in seconds without
  gigabytes of torch.

## What I would do differently

- Build the retrieval probe on day one, before the answer evaluation: most bugs were
  retrieval bugs that looked like generation bugs.
- Measure retrieval with recall@k against labelled pages rather than judging final answers by
  keywords.

A public, open-data version of this pipeline with a proper retrieval evaluation is this
repository: see the [README](../README.md).
