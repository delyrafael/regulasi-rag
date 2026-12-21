import json

import numpy as np
import pytest

from regulasi_rag import glossary
from regulasi_rag.bm25 import BM25
from regulasi_rag.corpus import EVAL_FILE
from regulasi_rag.evaluate import evaluate, first_hit_rank, load_questions
from regulasi_rag.ingest import Unit, load_units
from regulasi_rag.retrieve import Hit, Retriever, article_key, distinct_articles, rrf
from regulasi_rag.text import tokenize


def unit(doc, pasal, text="x", part="batang"):
    return Unit(id=f"{doc}:{pasal}", doc_id=doc, pasal=pasal, part=part, bab="", ayat="", text=text)


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Pelindungan kepada konsumen yang dirugikan") == ["lindung", "konsumen", "rugi"]


def test_bm25_prefers_rare_matching_term():
    bm = BM25([["data", "pribadi"], ["data", "konsumen"], ["iklan"]])
    scores = bm.scores(["konsumen"])
    assert scores.argmax() == 1 and scores[2] == 0


def test_weighted_rrf():
    a = np.array([3.0, 2.0, 1.0])   # ranks 1, 2, 3
    b = np.array([1.0, 2.0, 3.0])   # ranks 3, 2, 1
    equal = rrf([(a, 1.0), (b, 1.0)])
    assert equal[0] == pytest.approx(equal[2])
    leaning = rrf([(a, 1.0), (b, 0.5)])
    assert leaning.argmax() == 0


def test_amendments_count_as_the_amended_article():
    assert article_key(unit("uu-1-2024", "27A")) == "uu-11-2008:27A"
    assert article_key(unit("uu-27-2022", "46")) == "uu-27-2022:46"


def test_distinct_articles_keeps_first_occurrence():
    hits = [Hit(unit("uu-19-2016", "45A"), 1), Hit(unit("uu-11-2008", "45A"), 1),
            Hit(unit("uu-8-1999", "4"), 1)]
    assert distinct_articles(hits) == ["uu-11-2008:45A", "uu-8-1999:4"]


def test_glossary_expands_everyday_words():
    assert "kegagalan Pelindungan Data Pribadi" in glossary.expand("Data saya bocor!")
    assert glossary.expand("pertanyaan tanpa istilah sehari-hari") == []


def test_first_hit_rank():
    assert first_hit_rank(["a", "b", "c"], ["c", "z"]) == 3
    assert first_hit_rank(["a"], ["z"]) is None


def test_bm25_mode_on_real_corpus_finds_breach_notice():
    r = Retriever(dense=False)
    top = distinct_articles(r.search("pemberitahuan tertulis kegagalan pelindungan data pribadi 3 x 24 jam",
                                     k=10, mode="bm25"))
    assert "uu-27-2022:46" in top[:3]
    with pytest.raises(RuntimeError):
        r.search("apa saja", mode="hybrid")


class FakeRetriever:
    def __init__(self, ranking):
        self.ranking = ranking

    def search(self, query, k, mode):
        return [Hit(unit(*key.split(":")), 1.0) for key in self.ranking]


def test_metrics():
    qs = load_questions("dev")[:2]
    fake = FakeRetriever(["pojk-22-2023:1", qs[0].gold[0]])
    m = evaluate(fake, qs, "hybrid")
    assert m["recall@1"] == 0 and m["recall@3"] == 0.5 and m["mrr@10"] == pytest.approx(0.25)


# --- the committed evaluation set ----------------------------------------------------------

def test_eval_set_is_balanced_and_gold_articles_exist():
    rows = [json.loads(line) for line in EVAL_FILE.open(encoding="utf-8")]
    keys = {article_key(u) for u in load_units() if u.part == "batang"}
    assert sum(r["split"] == "dev" for r in rows) == sum(r["split"] == "test" for r in rows) == 20
    assert all(not r["gold"] for r in rows if r["split"] == "oos")
    missing = [g for r in rows for g in r["gold"] if g not in keys]
    assert missing == []


def test_glossary_uses_no_test_only_words():
    test_words = " ".join(q.question.lower() for q in load_questions("test"))
    dev_words = " ".join(q.question.lower() for q in load_questions("dev"))
    leaked = [p for p in glossary.GLOSSARY if p in test_words and p not in dev_words
              and p not in {"toko", "bank", "blokir"}]   # general vocabulary, not from either split
    assert leaked == []
