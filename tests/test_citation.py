import numpy as np
import pytest

from regulasi_rag import citation
from regulasi_rag.answer import pick_sources
from regulasi_rag.corpus import BY_ID
from regulasi_rag.evaluate import load_questions
from regulasi_rag.ingest import load_units
from regulasi_rag.retrieve import Retriever

UNITS = load_units()


@pytest.mark.parametrize(("query", "expected"), [
    ("UU 27/2022 Pasal 46", [("uu-27-2022", "46", True)]),
    ("apa isi pasal 46 Undang-Undang Nomor 27 Tahun 2022?", [("uu-27-2022", "46", True)]),
    ("Pasal 46 ayat (1) UU PDP", [("uu-27-2022", "46", False)]),
    ("pasal 27a uu ite", [("uu-11-2008", "27A", False)]),
    ("POJK No. 22 Tahun 2023 pasal 5", [("pojk-22-2023", "5", True)]),
    ("Pasal 4 UU Perlindungan Konsumen", [("uu-8-1999", "4", False)]),
    ("beda Pasal 46 UU PDP dan Pasal 4 UU 8/1999", [("uu-27-2022", "46", False), ("uu-8-1999", "4", True)]),
    ("Pasal 5 UU 13/2003 tentang ketenagakerjaan", []),   # not in the corpus
    ("Pasal 46 mengatur apa?", []),                       # which law?
    ("apa itu UU PDP?", []),
])
def test_parse(query, expected):
    assert citation.parse(query) == expected


def test_every_article_is_found_by_its_citation():
    articles = {(u.doc_id, u.pasal) for u in UNITS if u.part == "batang"}
    for doc_id, pasal in articles:
        found = citation.lookup(f"{BY_ID[doc_id].short} Pasal {pasal}", UNITS)
        assert found and (found[0].doc_id, found[0].pasal) == (doc_id, pasal)


def test_amended_article_shows_the_cited_and_the_current_version():
    def docs(query):
        return list(dict.fromkeys(u.doc_id for u in citation.lookup(query, UNITS)))
    assert docs("Pasal 27 UU ITE") == ["uu-1-2024"]
    assert docs("UU 11/2008 Pasal 27") == ["uu-11-2008", "uu-1-2024"]
    assert docs("UU 11/2008 Pasal 27A") == ["uu-1-2024"]   # inserted by the amendment
    assert docs("UU 27/2022 Pasal 999") == []


def test_evaluation_questions_do_not_use_the_lookup():
    assert [q.id for q in load_questions("all") if citation.parse(q.question)] == []


@pytest.fixture
def retriever(monkeypatch):
    class Dense:
        def scores(self, query):
            return np.zeros(len(UNITS))
    r = Retriever(UNITS, dense=False)
    r.dense = Dense()
    r.reranked = []

    def rerank(query, hits, k):
        r.reranked.append(query)
        return hits[:k]
    monkeypatch.setattr(r, "_rerank", rerank)
    return r


def test_cited_article_comes_first_without_duplicates(retriever):
    for mode in ("hybrid", "hybrid+glossary", "hybrid+rerank"):
        hits = retriever.search("UU 27/2022 Pasal 46", k=8, mode=mode)
        assert hits[0].key == "uu-27-2022:46" and hits[0].exact
        assert len(hits) == 8 == len({h.unit.id for h in hits})
    assert not any(h.exact for h in retriever.search("UU 27/2022 Pasal 46", mode="bm25"))


def test_only_a_bare_citation_skips_the_reranker(retriever):
    retriever.search("Pasal 46 ayat (1) UU PDP", mode="hybrid+rerank")
    assert retriever.reranked == []
    retriever.search("Pasal 46 UU PDP soal kebocoran data", mode="hybrid+rerank")
    assert len(retriever.reranked) == 1


def test_long_cited_article_keeps_all_its_passages(retriever):
    sources = pick_sources(retriever.search("Pasal 45 UU ITE", k=20, mode="hybrid+rerank"))
    assert [h.unit.id for h in sources[:4]] == [
        "uu-1-2024:B:45", "uu-1-2024:B:45-1", "uu-1-2024:B:45-2", "uu-1-2024:B:45-3"]
    assert len(sources) == 6
