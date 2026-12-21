"""Indonesian tokenisation for BM25: lowercase, stopwords, Sastrawi stemming (cached)."""

from __future__ import annotations

import re
from functools import lru_cache

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

STOPWORDS = frozenset("""
ada adalah agar akan apa apabila atas atau bagi bahwa banyak beberapa belum berapa bila
bisa boleh dalam dan dapat dari demikian dengan di dia hal harus hanya ia ini itu jika juga
kalau kami kapan karena ke kepada lain lebih maka mana masih mereka meliputi oleh pada para
saja sama sampai saya sebagai sebagaimana secara sejak sesuai setelah setiap suatu tanpa
telah tentang terhadap tersebut tidak untuk yaitu yang ayat huruf pasal dimaksud
""".split())  # noqa: SIM905

_TOKEN = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def _stemmer():
    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    return _stemmer().stem(word) if word.isalpha() and len(word) > 3 else word


def tokenize(text: str, use_stem: bool = True) -> list[str]:
    words = [w for w in _TOKEN.findall(text.lower()) if w not in STOPWORDS and len(w) > 1]
    return [stem(w) for w in words] if use_stem else words
