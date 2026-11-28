"""The RAG pipeline: ingest documents, retrieve passages, generate a cited answer."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import config, prompts
from .chunking import Chunk, chunk_segments
from .loaders import load_file
from .vector_store import VectorStore

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Source:
    number: int      # the [n] used in the prompt and the answer
    chunk: Chunk
    score: float     # cosine similarity, higher is more relevant

    @property
    def label(self) -> str:
        return f"{self.chunk.source}, p. {self.chunk.page}" if self.chunk.page else self.chunk.source


@dataclass
class Answer:
    text: str
    sources: list[Source]
    cited: list[int]     # source numbers the answer cites that exist
    invalid: list[int]   # numbers the answer cites that do not exist (should be empty)


class RAGPipeline:
    def __init__(self, embedder, llm=None, store: VectorStore | None = None,
                 top_k: int | None = None, chunk_words: int | None = None,
                 overlap: int | None = None):
        self.embedder = embedder
        self.llm = llm                       # None = retrieval-only mode
        self.store = store or VectorStore()
        self.top_k = top_k or config.TOP_K
        self.chunk_words = chunk_words or config.CHUNK_WORDS
        self.overlap = overlap if overlap is not None else config.CHUNK_OVERLAP

    # ----- indexing -----
    def ingest(self, paths: list[str | Path]) -> int:
        chunks: list[Chunk] = []
        for path in paths:
            chunks.extend(chunk_segments(load_file(path), self.chunk_words, self.overlap))
        if not chunks:
            return 0
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.add(chunks, vectors)
        return len(chunks)

    def save(self, directory: str | Path) -> None:
        self.store.save(directory)

    @classmethod
    def load(cls, directory: str | Path, embedder, llm=None, **kwargs) -> "RAGPipeline":
        return cls(embedder, llm=llm, store=VectorStore.load(directory), **kwargs)

    # ----- querying -----
    def retrieve(self, question: str) -> list[Source]:
        if len(self.store) == 0:
            return []
        query_vec = self.embedder.embed([question])[0]
        return [Source(i + 1, chunk, score)
                for i, (chunk, score) in enumerate(self.store.search(query_vec, self.top_k))]

    def ask(self, question: str) -> Answer:
        sources = self.retrieve(question)
        if not sources:
            return Answer("No documents are indexed yet. Run the index command first.", [], [], [])

        context = "\n\n".join(f"[{s.number}] ({s.label})\n{s.chunk.text}" for s in sources)

        if self.llm is None:  # retrieval-only mode, no key needed
            text = "Most relevant passages (set GROQ_API_KEY for a generated answer):\n\n" + \
                   "\n\n".join(f"[{s.number}] ({s.label}) {s.chunk.text[:400]}…" for s in sources)
        else:
            text = self.llm.complete(prompts.SYSTEM, prompts.user_prompt(question, context))

        cited = sorted({int(n) for n in _CITATION.findall(text)})
        valid = {s.number for s in sources}
        return Answer(
            text=text,
            sources=sources,
            cited=[n for n in cited if n in valid],
            invalid=[n for n in cited if n not in valid],
        )
