"""Hybrid retrieval: BM25 + dense, fused with reciprocal rank fusion, plus glossary variants."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from regulasi_rag import citation, glossary, tracing
from regulasi_rag.bm25 import BM25
from regulasi_rag.corpus import BY_ID
from regulasi_rag.ingest import Unit, load_units
from regulasi_rag.text import tokenize

RRF_K = 60
BM25_WEIGHT = 0.5   # tuned on the dev split only
MODES = ("bm25", "dense", "hybrid", "hybrid+glossary", "hybrid+rerank")
DEFAULT_MODE = "hybrid"
RERANKER = "BAAI/bge-reranker-v2-m3-int8"


def article_key(unit: Unit) -> str:
    """Amendments count as the article they amend: UU 1/2024 Pasal 27A -> uu-11-2008:27A."""
    doc = BY_ID[unit.doc_id]
    return f"{doc.amends or doc.id}:{unit.pasal}"


def passage(unit: Unit) -> str:
    """What is indexed: the citation and chapter give the text its context."""
    return f"{unit.label}. {unit.bab}\n{unit.text}"


@dataclass
class Hit:
    unit: Unit
    score: float
    exact: bool = False   # the question names this article

    @property
    def key(self) -> str:
        return article_key(self.unit)


def rrf(rankings: list[tuple[np.ndarray, float]], k: int = RRF_K) -> np.ndarray:
    """Weighted reciprocal rank fusion of (scores, weight) pairs."""
    fused = np.zeros(len(rankings[0][0]))
    for scores, weight in rankings:
        order = np.argsort(-scores)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        fused += weight / (k + ranks)
    return fused


class Retriever:
    def __init__(self, units: list[Unit] | None = None, model: str = "e5-large", dense: bool = True,
                 bm25_weight: float = BM25_WEIGHT):
        self.units = units if units is not None else load_units()
        texts = [passage(u) for u in self.units]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.bm25_weight = bm25_weight
        self._reranker = None
        self.dense = None
        if dense:
            from regulasi_rag.dense import DenseIndex
            self.dense = DenseIndex(texts, model)

    def scores(self, query: str, mode: str = DEFAULT_MODE) -> np.ndarray:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "bm25":
            return self._bm25(query)
        if self.dense is None:
            raise RuntimeError("dense index not loaded")
        if mode == "dense":
            return self._dense(query)
        variants = [query]
        if mode == "hybrid+glossary" and (terms := glossary.expand(query)):
            variants.append(query + " " + " ".join(terms))
        rankings = []
        for v in variants:
            rankings += [(self._bm25(v), self.bm25_weight), (self._dense(v), 1.0)]
        return rrf(rankings)

    def _bm25(self, query: str) -> np.ndarray:
        with tracing.span("retrieve.bm25"):
            return self.bm25.scores(tokenize(query))

    def _dense(self, query: str) -> np.ndarray:
        with tracing.span("retrieve.dense"):
            return self.dense.scores(query)

    def search(self, query: str, k: int = 8, mode: str = DEFAULT_MODE) -> list[Hit]:
        with tracing.span("retrieve", mode=mode, k=k):
            if not mode.startswith("hybrid"):   # single channels stay pure, for comparison
                return self._ranked(query, k, mode)
            cited = citation.lookup(query, self.units)
            if mode == "hybrid+rerank":
                hits = self._ranked(query, 20, "hybrid")
                if not (cited and citation.is_bare(query)):
                    hits = self._rerank(query, hits, 20)
            else:
                hits = self._ranked(query, k, mode)
            exact = [Hit(u, hits[0].score, exact=True) for u in cited]
            return (exact + [h for h in hits if h.unit not in cited])[:k]

    def _ranked(self, query: str, k: int, mode: str) -> list[Hit]:
        scores = self.scores(query, mode)
        order = np.argsort(-scores)
        return [Hit(self.units[i], float(scores[i])) for i in order[:k]]

    def _rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            from regulasi_rag.dense import CACHE_DIR
            self._reranker = TextCrossEncoder(RERANKER, cache_dir=str(CACHE_DIR / "models"))
        with tracing.span("retrieve.rerank", candidates=len(hits)):
            scores = list(self._reranker.rerank(query, [passage(h.unit) for h in hits]))
        ranked = sorted(zip(scores, hits, strict=True), key=lambda x: -x[0])
        return [Hit(h.unit, float(s)) for s, h in ranked[:k]]


def distinct_articles(hits: list[Hit]) -> list[str]:
    seen: list[str] = []
    for h in hits:
        if h.key not in seen:
            seen.append(h.key)
    return seen
