"""The regulations in the corpus. All texts come from JDIH BPK (peraturan.bpk.go.id)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
UNITS_FILE = ROOT / "data" / "units.jsonl"
EVAL_FILE = ROOT / "data" / "eval" / "questions.jsonl"


@dataclass(frozen=True)
class Doc:
    id: str
    short: str
    title: str
    file: str
    source_url: str
    amends: str | None = None  # id of the law this one amends


DOCS: tuple[Doc, ...] = (
    Doc("uu-27-2022", "UU 27/2022", "Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi",
        "uu-27-2022-pdp.pdf", "https://peraturan.bpk.go.id/Details/229798/uu-no-27-tahun-2022"),
    Doc("uu-8-1999", "UU 8/1999", "Undang-Undang Nomor 8 Tahun 1999 tentang Perlindungan Konsumen",
        "uu-8-1999-perlindungan-konsumen.pdf", "https://peraturan.bpk.go.id/Details/45288/uu-no-8-tahun-1999"),
    Doc("uu-11-2008", "UU 11/2008", "Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik",
        "uu-11-2008-ite.pdf", "https://peraturan.bpk.go.id/Details/37589"),
    Doc("uu-19-2016", "UU 19/2016", "Undang-Undang Nomor 19 Tahun 2016 tentang Perubahan atas UU 11/2008 (ITE)",
        "uu-19-2016-ite-perubahan-1.pdf", "https://peraturan.bpk.go.id/Details/37582/uu-no-19-tahun-2016",
        amends="uu-11-2008"),
    Doc("uu-1-2024", "UU 1/2024", "Undang-Undang Nomor 1 Tahun 2024 tentang Perubahan Kedua atas UU 11/2008 (ITE)",
        "uu-1-2024-ite-perubahan-2.pdf", "https://peraturan.bpk.go.id/Details/274494/uu-no-1-tahun-2024",
        amends="uu-11-2008"),
    Doc("pojk-22-2023", "POJK 22/2023",
        "Peraturan OJK Nomor 22 Tahun 2023 tentang Pelindungan Konsumen dan Masyarakat di Sektor Jasa Keuangan",
        "pojk-22-2023-pelindungan-konsumen.pdf",
        "https://peraturan.bpk.go.id/Details/302699/peraturan-ojk-no-22-tahun-2023"),
)

BY_ID = {d.id: d for d in DOCS}
