"""Overlapping word-window chunking. Chunks never cross a page boundary."""
from __future__ import annotations

from dataclasses import dataclass

from .loaders import Segment


@dataclass
class Chunk:
    source: str
    page: int | None
    text: str


def chunk_segments(segments: list[Segment], size: int = 180, overlap: int = 40) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    chunks: list[Chunk] = []
    for seg in segments:
        words = seg.text.split()
        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            chunks.append(Chunk(seg.source, seg.page, " ".join(words[start:end])))
            if end == len(words):
                break
            start = end - overlap
    return chunks
