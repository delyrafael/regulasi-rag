import re

import pytest

from regulasi_rag.corpus import BY_ID, DOCS
from regulasi_rag.ingest import Unit, clean_lines, fix_ocr, load_units, parse, split_long


@pytest.mark.parametrize("raw,expected", [
    ("Pasa722", "Pasal 22"),
    ("PasaJ2T", "Pasal 27"),
    ("Pasal2T", "Pasal 27"),
    ("' Pasal 23", "Pasal 23"),
    ("Pasa1 5", "Pasal 5"),
    ("Pasal 27A", "Pasal 27A"),
    ("Pasal 5 ayat (4) yang mensyaratkan", "Pasal 5 ayat (4) yang mensyaratkan"),
])
def test_fix_ocr_pasal_headings(raw, expected):
    assert fix_ocr(raw) == expected


def test_clean_lines_drops_page_furniture_and_joins_split_heading():
    raw = "\n".join(["PRESIDEN", "REPUELIK INDONESIA", "-3-", "SK No 190186A",
                     "Pasal 47. . .", "Pasal", "12", "(1) Isi ayat."])
    assert clean_lines(raw) == ["Pasal 12", "(1) Isi ayat."]


SAMPLE = """Menimbang a. bahwa
BAB I
KETENTUAN UMUM
Pasal 1
Dalam Undang-Undang ini yang dimaksud dengan:
1. Konsumen adalah setiap orang.
Bagian Kedua
Hak Konsumen
Pasal 2
(1) Konsumen berhak atas informasi yang benar.
(2) Pelaku usaha wajib beritikad baik.
Disahkan di Jakarta
PENJELASAN
I. UMUM
Undang-undang ini penting.
II. PASAL DEMI PASAL
Pasal 1
Cukup jelas yang panjang sekali.
Pasal 2
Ayat (1) Informasi yang benar artinya jujur.
"""


def test_parse_body_and_explanation():
    units = parse(BY_ID["uu-8-1999"], SAMPLE)
    body = {u.pasal: u for u in units if u.part == "batang"}
    assert set(body) == {"1", "2"}
    assert body["1"].bab == "BAB I KETENTUAN UMUM"
    assert "Bagian" not in body["1"].text and "Hak Konsumen" not in body["1"].text
    assert body["2"].text.splitlines()[0] == "(1) Konsumen berhak atas informasi yang benar."
    assert "Disahkan" not in body["2"].text
    expl = [u for u in units if u.part == "penjelasan"]
    assert [u.pasal for u in expl] == ["1", "2"]
    assert expl[1].label == "Penjelasan UU 8/1999 Pasal 2"


def test_amendment_letter_b_read_as_8():
    raw = "Pasal I\nBeberapa ketentuan diubah:\nPasal 168\n(1) Isi pasal sisipan."
    units = parse(BY_ID["uu-1-2024"], raw)
    assert [u.pasal for u in units] == ["16B"]
    assert units[0].label.endswith("(perubahan UU ITE)")


def test_long_article_is_split_on_ayat():
    lines = [f"({i}) " + "kata " * 90 for i in range(1, 9)]
    pieces = split_long(lines)
    assert len(pieces) > 1
    assert pieces[0][0].startswith("(1)")
    assert sum(len(p) for _, p in pieces) == 8


def test_label_for_numbered_piece():
    u = Unit(id="x", doc_id="uu-27-2022", pasal="1", part="batang", bab="", ayat="angka 1-5", text="t")
    assert u.label == "UU 27/2022 Pasal 1 angka 1-5"


# --- the committed corpus -------------------------------------------------------------------

EXPECTED_LAST_PASAL = {"uu-27-2022": 76, "uu-8-1999": 65, "uu-11-2008": 54, "pojk-22-2023": 125}


@pytest.fixture(scope="module")
def units():
    return load_units()


@pytest.mark.parametrize("doc_id,last", EXPECTED_LAST_PASAL.items())
def test_every_body_article_is_present(units, doc_id, last):
    numbers = {int(re.match(r"\d+", u.pasal).group()) for u in units
               if u.doc_id == doc_id and u.part == "batang"}
    assert numbers == set(range(1, last + 1))


def test_units_are_bounded_and_unique(units):
    assert len({u.id for u in units}) == len(units)
    assert max(len(u.text) for u in units) < 4000
    assert {u.doc_id for u in units} == {d.id for d in DOCS}
