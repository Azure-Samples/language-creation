"""Entry point to run the two-stage indexing pipeline from scripts or CLIs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from src.config.settings import load_settings
from src.ingest_data.indexer import run_two_stage_indexer


@dataclass
class IndexerResult:
    documents_indexed: int
    chunks_indexed: int


def run_indexer(*, pdf_paths: Iterable[str], language: str = "matses") -> IndexerResult:
    settings = load_settings()
    paths = list(pdf_paths)[:1]
    chunks = run_two_stage_indexer(settings, paths, language=language)
    return IndexerResult(documents_indexed=len(paths), chunks_indexed=len(chunks))
