import httpx
import pytest
import respx

from regulasi_rag import gate, tracing
from regulasi_rag.answer import LLM

BASE = "https://openrouter.test/v1"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)   # never read the repo .env
    monkeypatch.setenv("OPENROUTER_BASE_URL", BASE)


@pytest.fixture
def trace_file(tmp_path):
    path = tmp_path / "t.jsonl"
    tracing.configure(path)
    yield path
    tracing.configure(None)


def test_nested_spans_share_a_trace_and_link_parents(trace_file):
    with tracing.span("question", id="q1") as outer:
        outer["note"] = "x"
        with tracing.span("retrieve"):
            pass
    with tracing.span("question", id="q2"):
        pass
    inner, q1, q2 = tracing.load(trace_file)
    assert inner["name"] == "retrieve" and inner["trace"] == q1["trace"] and inner["parent"] == q1["span"]
    assert q1["note"] == "x" and q1["parent"] is None
    assert q2["trace"] != q1["trace"]
    assert all(r["ms"] >= 0 for r in (inner, q1, q2))


def test_span_records_the_error_and_reraises(trace_file):
    with pytest.raises(ValueError), tracing.span("boom"):
        raise ValueError("bad")
    (rec,) = tracing.load(trace_file)
    assert rec["error"] == "ValueError: bad"


def test_no_sink_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("REGULASI_TRACE_FILE", raising=False)
    tracing.configure(None)
    with tracing.span("quiet"):
        pass
    assert not list(tmp_path.iterdir())


@respx.mock
def test_llm_call_span_carries_tokens_cost_and_finish_reason(trace_file):
    respx.post(f"{BASE}/chat/completions").mock(return_value=httpx.Response(200, json={
        "provider": "Anthropic",
        "choices": [{"message": {"content": "Jawaban [1]."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 40, "cost": 0.00011,
                  "completion_tokens_details": {"reasoning_tokens": 0}}}))
    text, usage = LLM(model="m", api_key="k").chat("s", "u", purpose="judge")
    (rec,) = tracing.load(trace_file)
    assert text == "Jawaban [1]." and usage["cost"] == 0.00011
    assert rec["name"] == "llm.chat" and rec["purpose"] == "judge" and rec["status"] == 200
    assert (rec["prompt_tokens"], rec["completion_tokens"], rec["cost"]) == (900, 40, 0.00011)
    assert rec["finish_reason"] == "stop" and rec["provider"] == "Anthropic"


@respx.mock
def test_failed_llm_call_is_traced_as_an_error(trace_file):
    respx.post(f"{BASE}/chat/completions").mock(return_value=httpx.Response(200, json={
        "choices": [{"message": {"content": None}, "finish_reason": "length"}], "usage": {}}))
    with pytest.raises(RuntimeError):
        LLM(model="m", api_key="k").chat("s", "u")
    (rec,) = tracing.load(trace_file)
    assert rec["finish_reason"] == "length" and "kosong" in rec["error"]


def test_summarize_percentiles_and_totals():
    spans = [{"name": "llm.chat", "ms": ms, "prompt_tokens": 10, "completion_tokens": 2, "cost": 0.001}
             for ms in (100, 200, 300, 400, 1000)] + [{"name": "retrieve", "ms": 5, "error": "x"}]
    s = tracing.summarize(spans)
    assert s["llm.chat"]["count"] == 5 and s["llm.chat"]["p50_ms"] == 300 and s["llm.chat"]["p95_ms"] == 1000
    assert s["llm.chat"]["prompt_tokens"] == 50 and s["llm.chat"]["cost_usd"] == 0.005
    assert s["retrieve"]["errors"] == 1
    assert "| llm.chat | 5 |" in tracing.table(s)


BASELINE = {"hybrid": {"recall@5": 0.95, "mrr@10": 0.73}, "bm25": {"recall@5": 0.75, "mrr@10": 0.55}}


def test_retrieval_gate_allows_one_question_of_noise():
    current = {"hybrid": {"recall@5": 0.90, "mrr@10": 0.74}, "bm25": {"recall@5": 0.75, "mrr@10": 0.50}}
    assert all(c.ok for c in gate.compare_retrieval(BASELINE, current, "test"))


def test_retrieval_gate_fails_on_a_real_drop_or_a_missing_mode():
    current = {"hybrid": {"recall@5": 0.85, "mrr@10": 0.73}}
    failed = {c.name for c in gate.compare_retrieval(BASELINE, current, "test") if not c.ok}
    assert failed == {"test hybrid recall@5", "test bm25 recall@5", "test bm25 mrr@10"}


def test_answer_gate_floors_and_ceilings():
    good = {"faithfulness": 0.95, "cites_a_gold_article": 1.0, "answered_in_scope": 0.975,
            "declined_out_of_scope": 1.0, "invalid_citations": 0}
    assert all(c.ok for c in gate.check_answers(good))
    bad = {**good, "faithfulness": 0.85, "invalid_citations": 2, "judge_unparsed": 1}
    failed = {c.name.split()[0] for c in gate.check_answers(bad) if not c.ok}
    assert failed == {"faithfulness", "invalid_citations", "judge_unparsed"}
