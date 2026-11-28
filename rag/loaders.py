"""Read documents into text segments. PDFs are split per page so citations can show page numbers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Segment:
    source: str        # file name
    page: int | None   # 1-based page, or None for plain text files
    text: str


def load_file(path: str | Path) -> list[Segment]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        segments = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                segments.append(Segment(path.name, number, text))
        return segments

    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        return [Segment(path.name, None, text)] if text else []

    raise ValueError(f"Unsupported file type: {suffix} (use .pdf, .txt or .md)")
