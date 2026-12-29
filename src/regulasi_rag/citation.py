"""Exact lookup for questions that name an article, such as "Pasal 46 UU PDP".

Ranked search is weak here: article numbers are common tokens, and embeddings barely separate
one number from the next. The lookup needs both a law and an article number; anything less is
left to the ranked search.
"""

from __future__ import annotations

import re

from regulasi_rag.corpus import BY_ID, DOCS
from regulasi_rag.ingest import Unit
from regulasi_rag.text import tokenize

_PASAL = re.compile(r"\bpasal\s*(\d{1,3}[a-z]?)\b", re.I)
_NUMBERED = re.compile(
    r"\b(uu|undang-undang|pojk|peraturan ojk)\s*(?:nomor|no\.?)?\s*(\d+)\s*(?:/|tahun)\s*(\d{4})\b", re.I)
_UU = r"\b(?:uu|undang-undang)\s+"
_NAMED = (
    (re.compile(_UU + r"(?:pdp|per?lindungan data pribadi)\b", re.I), "uu-27-2022"),
    (re.compile(_UU + r"per?lindungan konsumen\b|\buupk\b", re.I), "uu-8-1999"),
    (re.compile(_UU + r"(?:ite|informasi dan transaksi elektronik)\b", re.I), "uu-11-2008"),
)


def _laws(query: str) -> list[tuple[re.Match[str], str | None, bool]]:
    """(match, doc id, cited by number). The id is None for a law outside the corpus."""
    found = []
    for m in _NUMBERED.finditer(query):
        kind = "uu" if m[1].lower().startswith("u") else "pojk"
        doc_id = f"{kind}-{int(m[2])}-{m[3]}"
        found.append((m, doc_id if doc_id in BY_ID else None, True))
    for pattern, doc_id in _NAMED:
        found += [(m, doc_id, False) for m in pattern.finditer(query)]
    return found


def _gap(a: re.Match[str], b: re.Match[str]) -> int:
    return max(a.start() - b.end(), b.start() - a.end())


def parse(query: str) -> list[tuple[str, str, bool]]:
    """(doc id, article, cited by number) for each article named, paired with the nearest law."""
    laws = _laws(query)
    out = []
    for m in _PASAL.finditer(query):
        if not laws:
            break
        _, doc_id, numbered = min(laws, key=lambda law: _gap(m, law[0]))
        ref = (doc_id, m[1].upper(), numbered)
        if doc_id and ref not in out:
            out.append(ref)
    return out


def lookup(query: str, units: list[Unit]) -> list[Unit]:
    """Body text of the cited articles, in document order.

    An amended article has several versions. The latest is always returned; the version cited
    by number comes first, so "UU 11/2008 Pasal 27" shows the 2008 text and the current one.
    """
    out: list[Unit] = []
    for doc_id, pasal, numbered in parse(query):
        base = BY_ID[doc_id].amends or doc_id
        family = [d.id for d in DOCS if base in (d.id, d.amends)]   # DOCS lists amendments in order
        bodies = {d: [u for u in units if (u.doc_id, u.pasal, u.part) == (d, pasal, "batang")] for d in family}
        versions = [d for d in family if bodies[d]]
        if not versions:
            continue
        wanted = [doc_id] if numbered and doc_id in versions else []
        for d in dict.fromkeys([*wanted, versions[-1]]):
            out += [u for u in bodies[d] if u not in out]
    return out


def is_bare(query: str) -> bool:
    """True when the query is only a citation, so there is nothing for a reranker to judge."""
    rest = _PASAL.sub(" ", query)
    for pattern in (_NUMBERED, *(p for p, _ in _NAMED)):
        rest = pattern.sub(" ", rest)
    return not tokenize(rest)
