"""regulasi-rag: ingest | ask | eval | serve."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from regulasi_rag.corpus import ROOT  # noqa: E402
from regulasi_rag.retrieve import MODES  # noqa: E402

RESULTS_DIR = ROOT / "results"


def cmd_ingest(_: argparse.Namespace) -> int:
    from collections import Counter

    from regulasi_rag.ingest import build
    units = build()
    for (doc, part), n in sorted(Counter((u.doc_id, u.part) for u in units).items()):
        print(f"{doc:14} {part:11} {n:4}")
    print(f"{len(units)} unit -> data/units.jsonl")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from regulasi_rag.answer import LLM, answer
    from regulasi_rag.retrieve import Retriever
    ans = answer(args.question, Retriever(), LLM(), mode=args.mode)
    print(ans.text, "\n")
    for i, h in enumerate(ans.sources, 1):
        mark = "*" if i in ans.cited else " "
        print(f"{mark}[{i}] {h.unit.label}")
    cost = ans.usage.get("cost")
    if cost is not None:
        print(f"\nbiaya: ${cost:.4f}")
    return 0


def table(results: dict[str, dict], split: str) -> str:
    lines = [f"| Mode ({split}, n={next(iter(results.values()))['n']}) | R@1 | R@3 | R@5 | R@10 | MRR@10 |",
             "|---|---|---|---|---|---|"]
    for mode, m in results.items():
        lines.append(f"| {mode} | {m['recall@1']:.2f} | {m['recall@3']:.2f} | {m['recall@5']:.2f} "
                     f"| {m['recall@10']:.2f} | {m['mrr@10']:.2f} |")
    return "\n".join(lines)


def cmd_eval(args: argparse.Namespace) -> int:
    from regulasi_rag.evaluate import evaluate, load_questions
    from regulasi_rag.retrieve import Retriever
    retriever = Retriever(model=args.model)
    RESULTS_DIR.mkdir(exist_ok=True)
    report = [f"# Retrieval evaluation ({args.model})\n"]
    for split in ("dev", "test"):
        qs = load_questions(split)
        results = {mode: evaluate(retriever, qs, mode) for mode in args.modes}
        report.append(table(results, split) + "\n")
        print(table(results, split), "\n")
        (RESULTS_DIR / f"retrieval-{args.model}-{split}.json").write_text(
            json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    (RESULTS_DIR / f"retrieval-{args.model}.md").write_text("\n".join(report), encoding="utf-8")
    if args.answers:
        return eval_answers(retriever)
    return 0


def eval_answers(retriever) -> int:
    from regulasi_rag.answer import LLM, answer
    from regulasi_rag.evaluate import load_questions
    from regulasi_rag.judge import judge
    llm = LLM()
    rows, cost = [], 0.0
    for q in load_questions("all"):
        t = time.time()
        ans = answer(q.question, retriever, llm)
        verdict = judge(ans, llm)
        cost += (ans.usage.get("cost") or 0) + (verdict.get("usage", {}).get("cost") or 0)
        rows.append({"id": q.id, "split": q.split, "question": q.question, "gold": q.gold,
                     "answer": ans.text, "sources": [h.unit.label for h in ans.sources],
                     "cited_keys": ans.cited_keys, "not_covered": ans.not_covered,
                     "invalid_citations": ans.invalid_citations, "claims": verdict["claims"],
                     "unsupported": verdict["unsupported"], "seconds": round(time.time() - t, 1)})
        print(f"{q.id} cited={ans.cited} unsupported={len(verdict['unsupported'])}", file=sys.stderr)
    inscope = [r for r in rows if r["gold"]]
    oos = [r for r in rows if not r["gold"]]
    summary = {
        "answers": len(rows),
        "cites_a_gold_article": sum(any(k in r["gold"] for k in r["cited_keys"]) for r in inscope) / len(inscope),
        "answered_in_scope": sum(not r["not_covered"] for r in inscope) / len(inscope),
        "declined_out_of_scope": sum(r["not_covered"] for r in oos) / max(len(oos), 1),
        "invalid_citations": sum(len(r["invalid_citations"]) for r in rows),
        "claims": sum(r["claims"] for r in rows),
        "unsupported_claims": sum(len(r["unsupported"]) for r in rows),
        "cost_usd": round(cost, 4),
    }
    summary["faithfulness"] = 1 - summary["unsupported_claims"] / max(summary["claims"], 1)
    Path(RESULTS_DIR / "answers.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    uvicorn.run("regulasi_rag.web:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="regulasi-rag", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="PDF -> data/units.jsonl").set_defaults(fn=cmd_ingest)
    a = sub.add_parser("ask", help="jawab satu pertanyaan")
    a.add_argument("question")
    a.add_argument("--mode", default="hybrid+rerank", choices=MODES)
    a.set_defaults(fn=cmd_ask)
    e = sub.add_parser("eval", help="evaluasi retrieval (dan jawaban dengan --answers)")
    e.add_argument("--model", default="e5-large", choices=["minilm", "mpnet", "e5-large"])
    e.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    e.add_argument("--answers", action="store_true", help="juga evaluasi jawaban (memanggil LLM)")
    e.set_defaults(fn=cmd_eval)
    s = sub.add_parser("serve", help="UI web lokal")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
