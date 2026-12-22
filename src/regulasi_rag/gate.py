"""Regression gates.

Retrieval is deterministic, so it is compared with the committed baseline in ``results/``: a
metric may not fall by more than the tolerance (default 0.05, one question in twenty, to
absorb ONNX rounding across CPUs). Answers come from an LLM and vary from run to run, so they
are held to fixed floors instead of an exact baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

GATED_METRICS = ("recall@5", "mrr@10")
TOLERANCE = 0.05

# Floors for the answer evaluation (results/answers.json "summary"). The first committed run
# scored faithfulness 0.95, gold citation 1.00, answered in scope 0.975, declined 1.00.
ANSWER_FLOORS = {
    "faithfulness": 0.90,
    "cites_a_gold_article": 0.95,
    "answered_in_scope": 0.95,
    "declined_out_of_scope": 1.0,
}
ANSWER_CEILINGS = {
    "invalid_citations": 0,
    "judge_unparsed": 0,
}


@dataclass
class Check:
    name: str
    baseline: float | None
    current: float
    ok: bool

    def row(self) -> str:
        base = "" if self.baseline is None else f"{self.baseline:.3f}"
        delta = "" if self.baseline is None else f"{self.current - self.baseline:+.3f}"
        return f"| {self.name} | {base} | {self.current:.3f} | {delta} | {'ok' if self.ok else 'FAIL'} |"


def compare_retrieval(baseline: dict[str, dict], current: dict[str, dict], split: str,
                      tolerance: float = TOLERANCE) -> list[Check]:
    """One check per (mode, metric) present in the baseline; a missing mode fails."""
    checks = []
    for mode, base in baseline.items():
        for metric in GATED_METRICS:
            cur = current.get(mode, {}).get(metric)
            if cur is None:
                checks.append(Check(f"{split} {mode} {metric}", base[metric], float("nan"), False))
                continue
            checks.append(Check(f"{split} {mode} {metric}", base[metric], cur,
                                cur >= base[metric] - tolerance - 1e-9))
    return checks


def check_answers(summary: dict) -> list[Check]:
    checks = [Check(f"{k} >= {floor}", None, float(summary.get(k, 0)), summary.get(k, 0) >= floor)
              for k, floor in ANSWER_FLOORS.items()]
    checks += [Check(f"{k} <= {ceiling}", None, float(summary.get(k, 0)), summary.get(k, 0) <= ceiling)
               for k, ceiling in ANSWER_CEILINGS.items()]
    return checks


def report(checks: list[Check]) -> str:
    lines = ["| Check | baseline | current | delta | result |", "|---|---|---|---|---|"]
    return "\n".join(lines + [c.row() for c in checks])
