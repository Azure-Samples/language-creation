"""Ingest and annotate PDF chunks using a Semantic Kernel based agent.

This module exposes the ChunkAnnotator class which uses a configured Semantic
Kernel/Chat completion service to clean and classify text chunks extracted from
PDF files. The annotator expects the agent to return a JSON object containing
at least the keys ``chunk_clean``, ``language_concept`` and ``topic``. The
returned dictionary will be augmented with ``chunk_id``, ``file_name`` and
``page_number`` before being returned by ``annotate``.

Examples (non-executable):

    The agent should return JSON like::

        {
            "chunk_clean": "Cleaned text...",
            "language_concept": "Navajo",
            "topic": "Ceremony"
        }

    The ``annotate`` method will attach ``chunk_id``, ``file_name`` and
    ``page_number`` to this structure before returning it.
"""

from __future__ import annotations

import uuid
import logging
from typing import Any, Sequence

from dotenv import find_dotenv, load_dotenv

from src.ingest_data.embed import EmbeddingService


load_dotenv(find_dotenv())
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class SemanticChunker:
    def __init__(self, window_size: int = 3, overlapping: bool = True):
        self.window_size = max(1, window_size)
        self.overlapping = overlapping

    @staticmethod
    def prepare_batch(
        file_name: str,
        chunked_data: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        for chunk in chunked_data:
            chunk["file_name"] = file_name
            chunk["page_number"] = f"{chunk['start_page']}-{chunk['end_page']}"
        return chunked_data

    def build_chunks(self, pages: Sequence[str]) -> list[dict[str, Any]]:
        document_size = len(pages)
        if document_size == 0:
            return []

        chunked_data: list[dict[str, Any]] = []
        window_size = self.window_size
        if self.overlapping:
            for i in range(0, document_size - window_size + 1):
                group = pages[i : i + window_size]
                chunked_data.append(
                    {
                        "chunk_id": uuid.uuid4().hex[:8],
                        "start_page": i + 1,
                        "end_page": i + window_size,
                        "raw": "\n".join(group)
                    }
                )
        else:
            page_index = 0
            while page_index < document_size:
                group = pages[page_index : page_index + window_size]
                start = page_index + 1
                end = start + len(group) - 1
                chunked_data.append(
                    {
                        "chunk_id": uuid.uuid4().hex[:8],
                        "start_page": start,
                        "end_page": end,
                        "raw": "\n".join(group)
                    }
                )
                page_index += window_size
        return chunked_data
