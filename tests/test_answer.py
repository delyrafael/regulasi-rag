import json

import httpx
import pytest
import respx

from regulasi_rag.answer import LLM, NOT_COVERED, answer, build_prompt, check_citations, pick_sources
from regulasi_rag.ingest import Unit
from regulasi_rag.retrieve import Hit

URL = "https://openrouter.test/v1/chat/completions"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)   # never read the repo .env
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.test/v1")


def hit(doc, pasal, text="Isi pasal."):
    return Hit(Unit(id=f"{doc}:{pasal}", doc_id=doc, pasal=pasal, part="batang", bab="", ayat="",
                    text=text), 1.0)


class FakeRetriever:
    def search(self, query, k, mode):
        return [hit("uu-27-2022", "46", "(1) ... paling lambat 3 x 24 jam ..."),
                hit("uu-27-2022", "46"), hit("uu-27-2022", "30")]


def reply(content, cost=0.0004):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                                     "usage": {"cost": cost}})


def test_check_citations_drops_out_of_range():
    text, valid, invalid = check_citations("Benar [1]. Juga [2][7].", 3)
    assert (text, valid, invalid) == ("Benar [1]. Juga [2].", [1, 2], [7])


@pytest.mark.parametrize(("raw", "expected"), [
    ("Benar [1, 2].", ("Benar [1][2].", [1, 2], [])),
    ("Benar [1,9].", ("Benar [1].", [1], [9])),
    ("Benar [1-3].", ("Benar [1][2][3].", [1, 2, 3], [])),
    ("Benar [2\u20139].", ("Benar [2][3].", [2, 3], [9])),
    ("Benar [1; 3-3].", ("Benar [1][3].", [1, 3], [])),
    ("Pasal 5 ayat (1) [huruf a].", ("Pasal 5 ayat (1) [huruf a].", [], [])),
])
def test_check_citations_reads_grouped_citations(raw, expected):
    assert check_citations(raw, 3) == expected


def test_pick_sources_one_per_article():
    picked = pick_sources(FakeRetriever().search("", 20, ""))
    assert [h.key for h in picked] == ["uu-27-2022:46", "uu-27-2022:30"]


def test_prompt_numbers_sources_with_labels():
    p = build_prompt("Berapa lama?", [hit("uu-27-2022", "46")])
    assert p.startswith("SUMBER:\n\n[1] UU 27/2022 Pasal 46\n")
    assert p.endswith("PERTANYAAN: Berapa lama?")


@respx.mock
def test_answer_sends_no_reasoning_and_maps_citations():
    route = respx.post(URL).mock(return_value=reply("Paling lambat 3 x 24 jam [1]."))
    ans = answer("Data bocor?", FakeRetriever(), LLM())
    body = json.loads(route.calls[0].request.content)
    assert body["reasoning"] == {"enabled": False} and body["temperature"] == 0
    assert route.calls[0].request.headers["Authorization"] == "Bearer sk-or-test"
    assert ans.cited_keys == ["uu-27-2022:46"] and not ans.not_covered
    assert ans.usage["cost"] == 0.0004


@respx.mock
def test_not_covered_answer_is_flagged():
    respx.post(URL).mock(return_value=reply(f"{NOT_COVERED}. Tarif PPN tidak ada di sumber."))
    assert answer("Tarif PPN?", FakeRetriever(), LLM()).not_covered


@respx.mock
def test_empty_completion_raises():
    respx.post(URL).mock(return_value=httpx.Response(200, json={
        "choices": [{"message": {"content": None}, "finish_reason": "length"}]}))
    with pytest.raises(RuntimeError, match="kosong \\(length\\)"):
        answer("q?", FakeRetriever(), LLM())


@respx.mock
def test_rejected_key():
    respx.post(URL).mock(return_value=httpx.Response(401))
    with pytest.raises(RuntimeError, match="ditolak"):
        answer("q?", FakeRetriever(), LLM())


def test_missing_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        LLM()
