"""A small in-memory vector index with cosine similarity, saved to disk as .npy + .json."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class VectorStore:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        vectors = _normalize(np.asarray(vectors, dtype=np.float32))
        self.chunks.extend(chunks)
        self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q = _normalize(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))[0]
        sims = self._vectors @ q
        k = min(k, len(self.chunks))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.chunks[i], float(sims[i])) for i in top]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks], indent=2))
        if self._vectors is not None:
            np.save(d / "vectors.npy", self._vectors)

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        d = Path(directory)
        if not (d / "chunks.json").exists():
            raise FileNotFoundError(f"No index found in {d}. Run the index command first.")
        store = cls()
        store.chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text())]
        if (d / "vectors.npy").exists():
            store._vectors = np.load(d / "vectors.npy")
        return store
