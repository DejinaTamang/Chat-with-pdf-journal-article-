"""Offline tests: a hash-based fake embedder and fake LLM, so no API key or model download."""
import re
import zlib

import numpy as np

from rag.chunking import Chunk, chunk_segments
from rag.loaders import Segment
from rag.pipeline import RAGPipeline
from rag.vector_store import VectorStore


class HashEmbedder:
    """Bag-of-words embedding with a deterministic hash, for tests only."""
    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[i, zlib.crc32(word.encode()) % self.dim] += 1
        return out


class FakeLLM:
    def complete(self, system, user, max_tokens=800, temperature=0.2):
        return "Paris is the capital of France [1]. Unsupported claim [9]."


def test_chunks_overlap_and_keep_page():
    words = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_segments([Segment("a.pdf", 3, words)], size=4, overlap=1)
    assert len(chunks) == 3
    assert all(c.page == 3 for c in chunks)
    assert chunks[0].text == "w0 w1 w2 w3"
    assert chunks[1].text.startswith("w3 ")  # overlap of one word


def test_vector_search_ranks_relevant_chunk_first():
    embedder = HashEmbedder()
    chunks = [Chunk("x", None, t) for t in [
        "photosynthesis converts light into chemical energy",
        "the stock market closed higher on Tuesday",
        "neural networks learn representations from data",
    ]]
    store = VectorStore()
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    top = store.search(embedder.embed(["how do neural networks learn"])[0], k=1)
    assert "neural networks" in top[0][0].text


def test_pipeline_end_to_end_flags_invalid_citations(tmp_path):
    doc = tmp_path / "facts.txt"
    doc.write_text("The capital of France is Paris. Berlin is the capital of Germany.")
    pipe = RAGPipeline(HashEmbedder(), llm=FakeLLM(), top_k=2)
    assert pipe.ingest([doc]) >= 1
    answer = pipe.ask("What is the capital of France?")
    assert answer.cited == [1]
    assert answer.invalid == [9]
    assert answer.sources[0].chunk.source == "facts.txt"


def test_save_and_load_index_roundtrip(tmp_path):
    doc = tmp_path / "notes.md"
    doc.write_text("Gradient descent updates parameters to reduce loss.")
    pipe = RAGPipeline(HashEmbedder(), top_k=1)
    pipe.ingest([doc])
    pipe.save(tmp_path / "index")

    loaded = RAGPipeline.load(tmp_path / "index", HashEmbedder(), top_k=1)
    assert len(loaded.store) == len(pipe.store)
    assert "Gradient" in loaded.retrieve("gradient descent")[0].chunk.text
