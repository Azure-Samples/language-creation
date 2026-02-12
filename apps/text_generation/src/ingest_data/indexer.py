from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Iterable, List

from src.config.settings import AppSettings
from src.domain.models import AggregatedChunk
from src.ingest_data.chunking import ChunkingModelClient, InstructionalChunkSynthesizer
from src.ingest_data.document_reader import DocumentReader
from src.ingest_data.repositories import CosmosChunkRepository
from src.ingest_data.vector_indexer import SearchVectorIndexer

logger = logging.getLogger(__name__)


class TwoStageIndexer:
    """Orchestrates the instructional chunk pipeline."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        reader: DocumentReader | None = None,
        synthesizer: InstructionalChunkSynthesizer | None = None,
        repository: CosmosChunkRepository | None = None,
        vector_indexer: SearchVectorIndexer | None = None,
        language: str,
    ) -> None:
        self._settings = settings
        self._reader = reader or DocumentReader()
        self._repository = repository or CosmosChunkRepository(settings)
        if synthesizer is None:
            model_client = ChunkingModelClient(settings)
            synthesizer = InstructionalChunkSynthesizer(model_client)
        self._synthesizer = synthesizer
        self._vector_indexer = vector_indexer or SearchVectorIndexer(settings)
        self._language = language

    async def index(self, paths: Iterable[str]) -> List[AggregatedChunk]:
        existing = await self._repository.list_chunks()
        logger.info("Loaded %s existing chunks from Cosmos", len(existing))
        produced: List[AggregatedChunk] = []
        limited_paths = list(paths)
        for path in limited_paths:
            file_path = Path(path)
            pages = self._reader.read(file_path)
            logger.info("Synthesizing chunks for %s", file_path.name)
            generated = await self._synthesizer.synthesize(
                file_path.name,
                pages,
                existing,
                language=self._language,
            )
            for chunk in generated:
                await self._repository.save_chunk(chunk)
            produced.extend(generated)
        if produced:
            await self._vector_indexer.index_chunks(produced)
        await self._repository.close()
        return produced


def run_two_stage_indexer(
    settings: AppSettings, pdf_paths: Iterable[str], *, language: str
) -> List[AggregatedChunk]:
    indexer = TwoStageIndexer(settings, language=language)
    return asyncio.run(indexer.index(pdf_paths))
