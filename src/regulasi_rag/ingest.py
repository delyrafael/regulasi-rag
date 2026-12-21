"""PDF -> clean lines -> one unit per Pasal (body) or per Pasal explanation (penjelasan).

The PDFs carry an OCR text layer, so the cleaning step removes page furniture (letterhead,
page numbers, decree codes, bottom-of-page catchwords) and repairs the OCR slips that would
break the Pasal boundaries ("Pasa1", "Pasal" and its number on two lines).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from pypdf import PdfReader

from regulasi_rag.corpus import DOCS, RAW_DIR, UNITS_FILE, Doc

MAX_CHARS = 1800  # a longer Pasal is split on its ayat

FURNITURE = [
    re.compile(r"^(SALINAN|PRES.{0,3}DEN,?)$", re.I),     # PRESIDEN and OCR variants
    re.compile(r"^REP.{0,7}\s*IN.{0,3}ONES.{0,4}$"),       # REPUBLIK INDONESIA and OCR variants
    re.compile(r"^[-–—\s]*[\dIl]{1,3}[-–—\s]*$"),       # page numbers: -3-, - 12 -
    re.compile(r"^[-–—]?\s*t?\d{1,3}\s*[-–—]$"),
    re.compile(r"^SK\s*No\b.*", re.I),
    re.compile(r"^.{0,60}(\.\s?){3}$"),                # catchword: "Pasal 47. . ." / "b. bahwa . . ."
    re.compile(r"^[A-Z]$"),                             # stray OCR letters
    re.compile(r"^Bag[a-z]{3,4}$"),                     # a section word split from its number
    re.compile(r"^(www\.)?jdih\.|^\S+\.go\.id$", re.I),
]
PASAL = re.compile(r"^Pasal\s*(\d+[A-Z]?)$")
ROMAN_PASAL = re.compile(r"^Pasal\s*(I{1,3}|IV|V)$")
BAB = re.compile(r"^BAB\s+([IVXLCivxl]+)$")
PASAL_DEMI = re.compile(r"^II\.\s*PASAL\s*DEMI\s*PASAL", re.I)
AYAT_START = re.compile(r"^\(\d+[a-z]?\)")
SECTION = re.compile(r"^(Bag[a-z]{3,4}|Paragraf)\s+\S+$")  # "Bagran" is OCR for Bagian


def is_heading(line: str) -> bool:
    """An all-caps title line between articles (BAB titles, BAB-level headings)."""
    letters = [c for c in line if c.isalpha()]
    return len(letters) >= 6 and sum(c.isupper() for c in letters) / len(letters) > 0.9


@dataclass
class Unit:
    id: str
    doc_id: str
    pasal: str
    part: str            # "batang" (body) or "penjelasan"
    bab: str
    ayat: str            # "" for the whole Pasal, "(1)-(3)" for a split piece
    text: str

    @property
    def label(self) -> str:
        from regulasi_rag.corpus import BY_ID
        doc = BY_ID[self.doc_id]
        base = f"{doc.short} Pasal {self.pasal}"
        if self.ayat:
            base += f" {self.ayat}" if self.ayat.startswith(("angka", "bagian")) else f" ayat {self.ayat}"
        if doc.amends:
            base += " (perubahan UU ITE)"
        if self.part == "penjelasan":
            base = "Penjelasan " + base
        if self.pasal == "?":  # noqa: SIM102
            base = f"Penjelasan {doc.short} (judul pasal tidak terbaca)"
        return base


def fix_ocr(line: str) -> str:
    line = line.strip().replace("ﬁ", "fi").replace("ﬂ", "fl")
    # a Pasal heading with OCR slips: "' Pasal 23", "Pasa722", "PasaJ2T", "Pasal2T", "Pasa1 5"
    m = re.fullmatch(r"[\W_]{0,3}Pasa[l1IJ7|]?\s*([0-9OoIlT]{1,3})([A-Z]?)", line)
    if m and re.search(r"\d", m.group(1)):
        digits = m.group(1).translate(str.maketrans("OoIlT", "00117"))
        line = f"Pasal {int(digits)}{m.group(2)}"
    return line


def clean_lines(raw: str) -> list[str]:
    lines = [fix_ocr(x) for x in raw.splitlines()]
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line or any(p.match(line) for p in FURNITURE):
            i += 1
            continue
        # "Pasal" and its number split over two lines
        if line == "Pasal" and i + 1 < len(lines) and re.fullmatch(r"\d+[A-Z]?", lines[i + 1]):
            line = f"Pasal {lines[i + 1]}"
            i += 1
        if line == "Pasal":   # orphan from a garbled column; drop
            i += 1
            continue
        out.append(line)
        i += 1
    return out


def join_text(lines: list[str]) -> str:
    """Join wrapped lines into paragraphs; keep ayat and list items on their own line."""
    text = ""
    for line in lines:
        starts_item = bool(AYAT_START.match(line) or re.match(r"^[a-z]\.\s", line)
                           or re.match(r"^\d+\.\s", line))
        if text and (starts_item or text.endswith((":", ";"))):
            text += "\n" + line
        else:
            text += (" " if text else "") + line
    text = re.sub(r"(\w)- (\w)", r"\1\2", text)   # hyphenation across lines
    return re.sub(r"[ \t]+", " ", text).strip()


ITEM_START = re.compile(r"^(\(\d+[a-z]?\)|\d+\.\s)")


def split_long(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Group a long Pasal into pieces of whole ayat (or numbered items) under MAX_CHARS."""
    pieces: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if ITEM_START.match(line) and current and sum(map(len, current)) > MAX_CHARS * 0.6:
            pieces.append(current)
            current = []
        current.append(line)
    if current:
        pieces.append(current)
    if len(pieces) == 1:
        if sum(map(len, lines)) <= 2 * MAX_CHARS:
            return [("", lines)]
        pieces, current = [], []   # no ayat to cut on: fall back to line windows
        for line in lines:
            if current and sum(map(len, current)) > MAX_CHARS:
                pieces.append(current)
                current = []
            current.append(line)
        pieces.append(current)
        return [(f"bagian {i + 1}", piece) for i, piece in enumerate(pieces)]
    out = []
    for piece in pieces:
        marks = [m.group(0).strip() for line in piece if (m := ITEM_START.match(line))]
        if not marks:
            label = ""
        elif marks[0].startswith("("):
            label = marks[0] if len(marks) == 1 else f"{marks[0]}-{marks[-1]}"
        else:
            nums = [x.rstrip(".") for x in marks]
            label = f"angka {nums[0]}" + (f"-{nums[-1]}" if len(nums) > 1 else "")
        out.append((label, piece))
    return out


def parse(doc: Doc, raw: str) -> list[Unit]:
    lines = clean_lines(raw)
    units: list[Unit] = []
    part, bab, pasal = "preamble", "", None
    pasal_bab = ""
    buf: list[str] = []
    seen: dict[tuple[str, str], int] = {}

    def flush():
        if pasal is None or not buf or part == "preamble":
            return
        size = sum(map(len, buf))
        label = pasal
        if part == "penjelasan" and size > 4 * MAX_CHARS:
            label = "?"  # the following Pasal headings are missing from the PDF text layer
        pieces = split_long(buf) if size > MAX_CHARS else [("", buf)]
        for ayat, piece in pieces:
            text = join_text(piece)
            if len(text) < 15:
                continue
            key = (part, label)
            n = seen.get(key, 0)
            seen[key] = n + 1
            suffix = f"-{n}" if n else ""
            units.append(Unit(id=f"{doc.id}:{'P' if part == 'penjelasan' else 'B'}:{label}{suffix}",
                              doc_id=doc.id, pasal=label, part=part, bab=pasal_bab if part == "batang" else "",
                              ayat=ayat, text=text))

    i = 0
    while i < len(lines):
        line = lines[i]
        if PASAL_DEMI.match(line):
            flush()
            part, pasal, buf = "penjelasan", None, []
        elif (re.match(r"^((I|l)\.\s*)?UMUM$", line) or line.startswith("PENJELASAN")
              or line.startswith(("Disahkan di", "Agar setiap orang mengetahuinya"))):
            flush()
            part, pasal, buf = "umum", None, []
        elif m := BAB.match(line):
            if part in ("batang", "preamble"):
                title = []
                while i + 1 < len(lines) and is_heading(lines[i + 1]):
                    i += 1
                    title.append(lines[i])
                bab = f"BAB {m.group(1).upper()} {' '.join(title)}".strip()
        elif part == "batang" and SECTION.match(line):
            while i + 1 < len(lines) and not PASAL.match(lines[i + 1]) and len(lines[i + 1]) < 90 \
                    and not AYAT_START.match(lines[i + 1]) and lines[i + 1][:1].isupper():
                i += 1   # the section title, up to the next Pasal heading
        elif part == "batang" and is_heading(line):
            pass
        elif (m := PASAL.match(line)) and part != "umum":
            flush()
            if part == "preamble":
                part = "batang"
            pasal, buf, pasal_bab = m.group(1), [], bab
            if doc.amends and re.fullmatch(r"\d{2}8", pasal):
                pasal = pasal[:2] + "B"   # OCR reads the inserted-article letter B as 8
        elif ROMAN_PASAL.match(line) and not doc.amends and line.endswith(" I"):
            flush()
            if part == "preamble":
                part = "batang"
            pasal, buf, pasal_bab = "1", [], bab
        elif ROMAN_PASAL.match(line):
            flush()
            if part == "preamble":
                part = "batang"
            pasal, buf = None, []
        elif pasal is not None:
            buf.append(line)
        i += 1
    flush()
    return units


def build() -> list[Unit]:
    units: list[Unit] = []
    for doc in DOCS:
        reader = PdfReader(RAW_DIR / doc.file)
        raw = "\n".join(page.extract_text() or "" for page in reader.pages)
        units.extend(parse(doc, raw))
    UNITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with UNITS_FILE.open("w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(asdict(u), ensure_ascii=False) + "\n")
    return units


def load_units() -> list[Unit]:
    with UNITS_FILE.open(encoding="utf-8") as f:
        return [Unit(**json.loads(line)) for line in f]
