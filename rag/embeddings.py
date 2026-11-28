"""Local embeddings with FastEmbed (free, no API key, runs on CPU)."""
from __future__ import annotations

import numpy as np


class FastEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding  # imported here so tests don't need it
        self.model = TextEmbedding(model_name=model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.embed(texts)), dtype=np.float32)
