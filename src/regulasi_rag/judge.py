"""Answer evaluation: citation accuracy (no model) and faithfulness (LLM judge)."""

from __future__ import annotations

import json
import re

from regulasi_rag import tracing
from regulasi_rag.answer import LLM, Answer, build_prompt

JUDGE_SYSTEM = """Anda pemeriksa jawaban. Diberikan SUMBER bernomor dan JAWABAN. Untuk setiap
kalimat JAWABAN yang berisi klaim, periksa apakah klaim itu didukung oleh sumber yang dikutip
kalimat tersebut. Parafrase dan ringkasan yang setia pada isi sumber dihitung DIDUKUNG; yang
tidak didukung hanya klaim yang menambah fakta, angka, atau syarat yang tidak ada di sumber.
Kalimat yang menyatakan bahwa sumber TIDAK mengatur sesuatu bukan klaim; jangan dihitung.
Balas HANYA JSON: {"claims": <jumlah klaim>, "unsupported": [<kalimat yang tidak didukung,
disalin singkat>]}"""


def judge(ans: Answer, llm: LLM) -> dict:
    if ans.not_covered:
        return {"claims": 0, "unsupported": []}
    prompt = build_prompt(ans.question, ans.sources) + f"\n\nJAWABAN:\n{ans.text}"
    with tracing.span("judge") as sp:
        raw, usage = llm.chat(JUDGE_SYSTEM, prompt, max_tokens=3000, reasoning=True, purpose="judge")
        match = re.search(r"\{.*\}", raw, re.S)
        try:
            verdict = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            verdict = {}
        sp.update(parsed=bool(verdict), claims=verdict.get("claims"),
                  unsupported=len(verdict.get("unsupported", []) or []))
    return {"claims": int(verdict.get("claims", 0) or 0),
            "unsupported": list(verdict.get("unsupported", []) or []), "usage": usage,
            "parsed": bool(verdict)}
