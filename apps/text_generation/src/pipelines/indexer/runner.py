"""Indexer runner placeholder.

Future implementation steps:
1. Load PDFs -> text (PyPDF / Document Intelligence adapter).
2. Window into N-page chunks (default 3) -> `Chunk` dataclasses.
3. Optional explanation via Azure OpenAI.
4. Upsert into Azure AI Search index (create if missing).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable


@dataclass
class IndexerResult:
    documents_indexed: int
    chunks_indexed: int


def run_indexer(*, pdf_paths: Iterable[str]) -> IndexerResult:  # minimal stub
    # Logic intentionally deferred to future PR
    docs = list(pdf_paths)
    return IndexerResult(documents_indexed=len(docs), chunks_indexed=0)
