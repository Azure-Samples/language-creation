from __future__ import annotations

"""Document acquisition utilities for the two-stage index pipeline."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PageSlice:
    number: int
    text: str


class DocumentReader:
    """Loads PDF files into ordered page slices."""

    def __init__(self, *, encoding_fallback: str = "utf-8") -> None:
        self._encoding_fallback = encoding_fallback

    def read(self, path: str | Path) -> List[PageSlice]:
        pdf_path = Path(path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported format: {pdf_path.suffix}")
        logger.debug("Reading PDF '%s'", pdf_path)
        pages: list[PageSlice] = []
        with pdf_path.open("rb") as handle:
            reader = PdfReader(handle)
            for idx, page in enumerate(reader.pages, start=1):
                try:
                    text = page.extract_text() or ""
                except Exception as exc:  # pragma: no cover - backend dependent
                    logger.warning("Failed to extract text from page %s: %s", idx, exc)
                    text = ""
                pages.append(PageSlice(number=idx, text=text))
        return pages

    def read_many(self, paths: Iterable[str | Path]) -> dict[str, List[PageSlice]]:
        mapping: dict[str, List[PageSlice]] = {}
        for path in paths:
            pdf_path = Path(path)
            mapping[pdf_path.name] = self.read(pdf_path)
        return mapping
