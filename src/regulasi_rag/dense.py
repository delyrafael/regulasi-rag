"""Dense embeddings on CPU with fastembed (ONNX), cached per model and corpus version."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from regulasi_rag.corpus import ROOT

CACHE_DIR = ROOT / ".cache" / "index"

MODELS = {
    "minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "mpnet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "e5-large": "intfloat/multilingual-e5-large",
}


def _prefixes(model: str) -> tuple[str, str]:
    return ("query: ", "passage: ") if "e5" in model else ("", "")


class DenseIndex:
    def __init__(self, passages: list[str], model_key: str = "minilm"):
        from fastembed import TextEmbedding

        self.model_name = MODELS[model_key]
        self.q_prefix, p_prefix = _prefixes(self.model_name)
        self.model = TextEmbedding(self.model_name, cache_dir=str(CACHE_DIR / "models"))
        digest = hashlib.sha1("\n\x00".join(passages).encode()).hexdigest()[:12]
        path = CACHE_DIR / f"{model_key}-{digest}.npy"
        if path.exists():
            self.matrix = np.load(path)
        else:
            vecs = list(self.model.embed([p_prefix + p for p in passages], batch_size=32))
            self.matrix = _normalise(np.array(vecs, dtype=np.float32))
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.matrix)

    def scores(self, query: str) -> np.ndarray:
        q = _normalise(np.array(list(self.model.embed([self.q_prefix + query])), dtype=np.float32))
        return self.matrix @ q[0]


def _normalise(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)


def cached_models() -> list[Path]:
    return sorted(CACHE_DIR.glob("*.npy"))
