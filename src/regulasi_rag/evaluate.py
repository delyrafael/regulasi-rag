"""Retrieval evaluation at article level: recall@k and MRR against labelled articles."""

from __future__ import annotations

import json
from dataclasses import dataclass

from regulasi_rag.corpus import EVAL_FILE
from regulasi_rag.retrieve import Retriever, distinct_articles

DEPTH = 40  # units fetched before collapsing to distinct articles


@dataclass
class Question:
    id: str
    split: str
    question: str
    gold: list[str]


def load_questions(split: str | None = None) -> list[Question]:
    with EVAL_FILE.open(encoding="utf-8") as f:
        qs = [Question(**json.loads(line)) for line in f]
    return [q for q in qs if split in (None, "all", q.split)]


def first_hit_rank(ranked: list[str], gold: list[str]) -> int | None:
    for i, key in enumerate(ranked, 1):
        if key in gold:
            return i
    return None


def evaluate(retriever: Retriever, questions: list[Question], mode: str,
             ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict:
    rows = []
    for q in questions:
        ranked = distinct_articles(retriever.search(q.question, k=DEPTH, mode=mode))
        rows.append({"id": q.id, "rank": first_hit_rank(ranked, q.gold), "top": ranked[:5]})
    n = len(rows) or 1
    metrics = {f"recall@{k}": sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n for k in ks}
    metrics["mrr@10"] = sum(1 / r["rank"] for r in rows if r["rank"] and r["rank"] <= 10) / n
    return {"mode": mode, "n": len(rows), **metrics, "rows": rows}
