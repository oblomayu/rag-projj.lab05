"""Слой 2.3: эмбеддинги. Основной режим — sentence-transformers (multilingual-e5-small).
Режим hash — детерминированные хэш-векторы, нужен только чтобы гонять автотесты без скачивания моделей."""
import hashlib
from functools import lru_cache

import numpy as np

from . import config
from .textutil import tokenize

_HASH_DIM = 512


class Embedder:
    def __init__(self, backend: str | None = None, model_name: str | None = None):
        self.backend = backend or config.EMBED_BACKEND
        self.model_name = model_name or config.EMBED_MODEL
        self._model = None
        if self.backend == "e5":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError("Установите sentence-transformers (pip install -r requirements.txt)") from e
            self._model = SentenceTransformer(self.model_name)
        elif self.backend != "hash":
            raise ValueError(f"Неизвестный EMBED_BACKEND: {self.backend}")

    @property
    def signature(self) -> str:
        return f"{self.backend}:{self.model_name if self.backend == 'e5' else 'hash'}"

    # e5-модели требуют префиксов "passage: " / "query: "
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(["passage: " + t for t in texts] if self.backend == "e5" else texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode(["query: " + text] if self.backend == "e5" else [text])[0]

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.backend == "e5":
            return np.asarray(self._model.encode(texts, normalize_embeddings=True, batch_size=32,
                                                 show_progress_bar=False), dtype="float32")
        return np.stack([self._hash_vec(t) for t in texts])

    @staticmethod
    def _hash_vec(text: str) -> np.ndarray:
        v = np.zeros(_HASH_DIM, dtype="float32")
        for tok in tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % _HASH_DIM] += 1.0 if (h >> 100) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
