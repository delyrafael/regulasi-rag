"""Tracing: one span per retrieval stage and per LLM call, written as JSON lines.

Off unless a sink is set (``REGULASI_TRACE_FILE`` or ``configure``). Spans that open inside
another span share its trace id, so one question's retrieval, answer and judge calls group
together. ``summarize`` turns a trace file into latency, token and cost figures per span name.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_sink: Path | None = None
_trace_id: ContextVar[str | None] = ContextVar("trace_id", default=None)
_parent: ContextVar[str | None] = ContextVar("parent", default=None)


def configure(path: str | Path | None) -> None:
    """Write spans to ``path`` (appending), or stop tracing with None."""
    global _sink
    _sink = Path(path) if path else None
    if _sink:
        _sink.parent.mkdir(parents=True, exist_ok=True)


def sink() -> Path | None:
    if _sink is None and (env := os.getenv("REGULASI_TRACE_FILE")):
        configure(env)
    return _sink


@contextmanager
def span(name: str, **attrs) -> Iterator[dict]:
    """Time a block. The yielded dict collects attributes; set ``error`` on failure."""
    trace = _trace_id.get()
    root = trace is None
    if root:
        trace = uuid.uuid4().hex[:16]
    span_id = uuid.uuid4().hex[:8]
    record = {"trace": trace, "span": span_id, "parent": _parent.get(), "name": name, **attrs}
    tokens = (_trace_id.set(trace) if root else None, _parent.set(span_id))
    start = time.perf_counter()
    try:
        yield record
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"[:300]
        raise
    finally:
        record["ms"] = round((time.perf_counter() - start) * 1000, 1)
        record["ts"] = round(time.time(), 3)
        _parent.reset(tokens[1])
        if tokens[0] is not None:
            _trace_id.reset(tokens[0])
        if (path := sink()) is not None:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(q * (len(s) - 1)))]


def summarize(spans: list[dict]) -> dict[str, dict]:
    """Per span name (LLM calls split by purpose): count, errors, p50/p95/max latency, and token and cost totals."""
    by_name: dict[str, list[dict]] = defaultdict(list)
    for s in spans:
        key = s["name"] + (f"[{s['purpose']}]" if s.get("purpose") else "")
        by_name[key].append(s)
    out = {}
    for name, items in sorted(by_name.items()):
        ms = [s["ms"] for s in items]
        out[name] = {
            "count": len(items),
            "errors": sum(1 for s in items if s.get("error")),
            "p50_ms": _pct(ms, 0.5), "p95_ms": _pct(ms, 0.95), "max_ms": max(ms),
            "prompt_tokens": sum(s.get("prompt_tokens") or 0 for s in items),
            "completion_tokens": sum(s.get("completion_tokens") or 0 for s in items),
            "cost_usd": round(sum(s.get("cost") or 0 for s in items), 5),
        }
    return out


def table(summary: dict[str, dict]) -> str:
    lines = ["| Span | n | errors | p50 ms | p95 ms | max ms | tokens in | tokens out | cost $ |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, m in summary.items():
        lines.append(f"| {name} | {m['count']} | {m['errors']} | {m['p50_ms']:.0f} | {m['p95_ms']:.0f} "
                     f"| {m['max_ms']:.0f} | {m['prompt_tokens']} | {m['completion_tokens']} "
                     f"| {m['cost_usd']:.4f} |")
    return "\n".join(lines)
