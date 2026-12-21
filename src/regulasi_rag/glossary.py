"""Everyday words -> the terms the regulations use.

Built only from the dev split of the evaluation set (and general legal vocabulary), so the
test split measures whether the mapping generalises. Keep entries generic: a phrase a member
of the public would say, mapped to the statutory term, never to an article number.
"""

from __future__ import annotations

import re

GLOSSARY: dict[str, str] = {
    "bocor": "kegagalan Pelindungan Data Pribadi",
    "data sensitif": "Data Pribadi yang bersifat spesifik",
    "dianggap sensitif": "Data Pribadi yang bersifat spesifik",
    "petugas khusus": "pejabat atau petugas yang melaksanakan fungsi Pelindungan Data Pribadi",
    "penjual": "pelaku usaha",
    "pembeli": "konsumen",
    "toko": "pelaku usaha",
    "hoaks": "berita bohong",
    "tanda tangan digital": "Tanda Tangan Elektronik",
    "online": "Transaksi Elektronik Kontrak Elektronik",
    "situs": "Sistem Elektronik",
    "blokir": "pemutusan Akses",
    "memblokir": "pemutusan Akses",
    "keluhan": "Pengaduan",
    "bank": "PUJK Pelaku Usaha Jasa Keuangan",
    "penagih utang": "penagihan kredit atau pembiayaan",
    "ringkasan produk": "ringkasan informasi produk dan/atau layanan",
}


def expand(query: str) -> list[str]:
    """Statutory terms for the everyday phrases found in the query."""
    q = query.lower()
    return [term for phrase, term in GLOSSARY.items() if re.search(rf"\b{re.escape(phrase)}", q)]
