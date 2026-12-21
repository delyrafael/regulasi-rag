"""A one-page local UI: ask a question, read the answer with its cited articles."""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from regulasi_rag.answer import LLM, answer
from regulasi_rag.corpus import BY_ID
from regulasi_rag.retrieve import Retriever

app = FastAPI(title="regulasi-rag")


@lru_cache(maxsize=1)
def _engine() -> tuple[Retriever, LLM]:
    return Retriever(), LLM()


class Ask(BaseModel):
    question: str = Field(min_length=5, max_length=500)


@app.post("/api/ask")
def ask(body: Ask) -> dict:
    retriever, llm = _engine()
    ans = answer(body.question, retriever, llm)
    return {
        "answer": ans.text,
        "not_covered": ans.not_covered,
        "sources": [{"n": i, "label": h.unit.label, "text": h.unit.text,
                     "url": BY_ID[h.unit.doc_id].source_url, "cited": i in ans.cited}
                    for i, h in enumerate(ans.sources, 1)],
    }


PAGE = """<!doctype html><html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>regulasi-rag</title>
<style>
body{font:16px/1.55 system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 16px;color:#1a1a1a}
h1{font-size:22px;margin:0 0 4px} p.sub{color:#555;margin:0 0 20px}
form{display:flex;gap:8px} input{flex:1;padding:10px 12px;font:inherit;border:1px solid #bbb;border-radius:6px}
button{padding:10px 16px;font:inherit;border:0;border-radius:6px;background:#1f4e79;color:#fff;cursor:pointer}
button:disabled{opacity:.6} #ans{margin:24px 0;white-space:pre-wrap}
details{border-top:1px solid #ddd;padding:8px 0} summary{cursor:pointer}
.cited summary{font-weight:600} .src{white-space:pre-wrap;color:#333;font-size:14px}
small{color:#666}
</style></head><body>
<h1>Tanya regulasi pelindungan konsumen dan data pribadi</h1>
<p class="sub">UU PDP, UU Perlindungan Konsumen, UU ITE beserta perubahannya, POJK 22/2023.
Jawaban dibuat dari pasal yang dikutip. Bukan nasihat hukum.</p>
<form id="f"><input id="q" placeholder="Contoh: data saya bocor, berapa lama perusahaan wajib memberi tahu?"
 required minlength="5"><button id="b">Tanya</button></form>
<div id="ans"></div><div id="srcs"></div>
<script>
const f=document.getElementById('f'),q=document.getElementById('q'),b=document.getElementById('b');
const ans=document.getElementById('ans'),srcs=document.getElementById('srcs');
f.onsubmit=async e=>{e.preventDefault();b.disabled=true;ans.textContent='Mencari pasal...';srcs.innerHTML='';
 try{const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({question:q.value})});if(!r.ok)throw new Error('HTTP '+r.status);const d=await r.json();
  ans.textContent=d.answer;
  for(const s of d.sources){const el=document.createElement('details');if(s.cited)el.className='cited';
   const sm=document.createElement('summary');
   sm.textContent='['+s.n+'] '+s.label+(s.cited?'':' (tidak dikutip)');
   const tx=document.createElement('div');tx.className='src';tx.textContent=s.text;
   const a=document.createElement('a');a.href=s.url;a.textContent='Sumber resmi (JDIH BPK)';a.target='_blank';
   a.rel='noopener';const sml=document.createElement('small');sml.appendChild(a);
   el.append(sm,tx,sml);srcs.appendChild(el);}
 }catch(err){ans.textContent='Gagal: '+err.message}finally{b.disabled=false}};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return PAGE
