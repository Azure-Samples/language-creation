"""Ingestão e indexação de PDFs usando Semantic Kernel para anotação de chunks.

Fluxo:
  1. Ler páginas do PDF
  2. Agrupar em janelas de 3 páginas (sem overlap)
  3. Agente (Semantic Kernel) limpa e classifica cada chunk retornando JSON
  4. Gerar embedding via Azure AI Inference
  5. Indexar no Azure AI Search (texto + vetor)
"""

from __future__ import annotations

import os
import glob
import asyncio
import logging
from typing import Any, Dict, List, Optional, Sequence

from dotenv import find_dotenv, load_dotenv

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    VectorSearch,
    HnswAlgorithmConfiguration,
    VectorSearchProfile,
    SemanticConfiguration,
    SemanticSearch,
    SemanticPrioritizedFields,
    SemanticField,
    AzureOpenAIVectorizer,
    AzureOpenAIVectorizerParameters,
)
from azure.core.exceptions import HttpResponseError

load_dotenv(find_dotenv())
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class SlidingWindowChunker:
    def __init__(self, window_size: int = 3, overlapping: bool = False):
        self.window_size = max(1, window_size)
        self.overlapping = overlapping

    def build_chunks(self, pages: Sequence[str]) -> list[dict[str, Any]]:
        n = len(pages)
        if n == 0:
            return []
        res: list[dict[str, Any]] = []
        w = self.window_size
        if self.overlapping:
            for i in range(0, n - w + 1):
                group = pages[i : i + w]
                res.append(
                    {
                        "chunk_id": _short_id(),
                        "start_page": i + 1,
                        "end_page": i + w,
                        "raw": "\n".join(group),
                    }
                )
        else:
            page_index = 0
            while page_index < n:
                group = pages[page_index : page_index + w]
                start = page_index + 1
                end = start + len(group) - 1
                res.append(
                    {
                        "chunk_id": _short_id(),
                        "start_page": start,
                        "end_page": end,
                        "raw": "\n".join(group),
                    }
                )
                page_index += w
        return res

    @staticmethod
    def prepare_batch(file_name: str, page_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for c in page_chunks:
            c["file_name"] = file_name
            c["page_number"] = f"{c['start_page']}-{c['end_page']}"
        return page_chunks


class SearchIndexService:
    def __init__(self, config: AppConfig):
        self._config = config
        self._cred = (
            AzureKeyCredential(config.search_service_key) if config.search_service_key else None
        )

    def _index_client(self) -> SearchIndexClient:
        if not self._cred:
            raise RuntimeError("Credencial de busca ausente")
        return SearchIndexClient(
            endpoint=self._config.search_service_endpoint, credential=self._cred
        )

    def _search_client(self, index_name: str) -> SearchClient:
        if not self._cred:
            raise RuntimeError("Credencial de busca ausente")
        return SearchClient(
            endpoint=self._config.search_service_endpoint,
            index_name=index_name,
            credential=self._cred,
        )

    def create_or_update_index(self, index_name: str) -> None:
        client = self._index_client()
        fields = [
            SearchField(name="chunk_id", type=SearchFieldDataType.String, key=True),
            SearchField(
                name="file_name",
                type=SearchFieldDataType.String,
                filterable=True,
                searchable=True,
                sortable=True,
                facetable=True,
                retrievable=True,
            ),
            SearchField(
                name="page_number",
                type=SearchFieldDataType.String,
                filterable=True,
                sortable=True,
                retrievable=True,
                facetable=False,
            ),
            SearchField(
                name="chunk",
                type=SearchFieldDataType.String,
                searchable=True,
                retrievable=True,
                filterable=False,
                sortable=False,
                facetable=False,
            ),
            SearchField(
                name="language_concept",
                type=SearchFieldDataType.String,
                filterable=True,
                facetable=True,
                sortable=True,
                retrievable=True,
            ),
            SearchField(
                name="topic",
                type=SearchFieldDataType.String,
                searchable=True,
                filterable=True,
                sortable=True,
                facetable=True,
                retrievable=True,
            ),
            # Campo vetorial: Azure Search exige searchable=True para campos de vetor
            SearchField(
                name="vector",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                retrievable=True,
                dimensions=self._config.embedding_dimensions,
                vector_search_dimensions=self._config.embedding_dimensions,
                vector_search_profile_name="underlyingHnswProfile",
            ),
        ]
        vector_search = VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="underlyingHnsw")],
            profiles=[
                VectorSearchProfile(
                    name="underlyingHnswProfile", algorithm_configuration_name="underlyingHnsw"
                )
            ],
            vectorizers=[
                AzureOpenAIVectorizer(
                    vectorizer_name="myVectorizer",
                    parameters=AzureOpenAIVectorizerParameters(
                        resource_url=self._config.embedding_vectorizer_endpoint,
                        model_name=self._config.embedding_vectorizer_model,
                        deployment_name=self._config.embedding_vectorizer_deployment,
                        api_key=self._config.azure_foundry_key,
                    ),
                )
            ],
        )
        semantic = SemanticSearch(
            configurations=[
                SemanticConfiguration(
                    name="my-semantic-config",
                    prioritized_fields=SemanticPrioritizedFields(
                        content_fields=[SemanticField(field_name="chunk")],
                        title_field=None,
                        keywords_fields=[],
                    ),
                )
            ]
        )
        index = SearchIndex(
            name=index_name, fields=fields, vector_search=vector_search, semantic_search=semantic
        )
        try:
            client.create_or_update_index(index)
            logger.info("Índice '%s' criado/atualizado", index_name)
        except (ValueError, RuntimeError, OSError, HttpResponseError) as exc:  # pragma: no cover
            logger.error("Falha criando índice %s: %s", index_name, exc)

    def upload_documents(self, index_name: str, documents: List[Dict[str, Any]]) -> List[bool]:
        if not documents:
            return []
        client = self._search_client(index_name)
        try:
            resp = client.upload_documents(documents)
            results: List[bool] = []
            for r in resp:
                succeeded = getattr(r, "succeeded", False)
                results.append(bool(succeeded))
            return results
        except (ValueError, RuntimeError, OSError, HttpResponseError) as exc:  # pragma: no cover
            logger.error("Falha upload docs: %s", exc)
            return [False] * len(documents)


class DocumentIndexer:
    def __init__(
        self,
        config: AppConfig,
        pdf_reader: PDFReaderService,
        chunker: SlidingWindowChunker,
        embedding_service: EmbeddingService,
        search_service: SearchIndexService,
        annotator: ChunkAnnotator,
    ):
        self._config = config
        self._pdf_reader = pdf_reader
        self._chunker = chunker
        self._embedding = embedding_service
        self._search = search_service
        self._annotator = annotator

    async def _annotate_chunks(
        self, chunks: List[Dict[str, Any]], concurrency: int = 5
    ) -> List[Dict[str, Any]]:
        sem = asyncio.Semaphore(concurrency)
        results: List[Optional[Dict[str, Any]]] = [None] * len(chunks)

        async def worker(i: int, ch: Dict[str, Any]):
            async with sem:
                ann = await self._annotator.annotate(ch)
                results[i] = ann

        await asyncio.gather(*(worker(i, c) for i, c in enumerate(chunks)))
        return [r for r in results if r]

    async def _embed_chunks(self, annotations: List[Dict[str, Any]], concurrency: int = 8) -> None:
        sem = asyncio.Semaphore(concurrency)

        async def worker(ann: Dict[str, Any]):
            async with sem:
                vec = await self._embedding.embed(ann.get("chunk_clean", ""))
                ann["vector"] = vec

        await asyncio.gather(*(worker(a) for a in annotations))

    def _prepare_docs(self, annotations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        docs: List[Dict[str, Any]] = []
        for a in annotations:
            docs.append(
                {
                    "chunk_id": a["chunk_id"],
                    "file_name": a.get("file_name"),
                    "page_number": a.get("page_number"),
                    "chunk": a.get("chunk_clean"),
                    "language_concept": a.get("language_concept"),
                    "topic": a.get("topic"),
                    "vector": a.get("vector", []),
                }
            )
        return docs

    async def index_pdf(self, pdf_path: str, index_name: Optional[str] = None) -> Dict[str, Any]:
        index_name = index_name or self._config.pdf_index_name
        pages = self._pdf_reader.read_pages(pdf_path)
        file_name = os.path.basename(pdf_path)
        raw_chunks = self._chunker.prepare_batch(file_name, self._chunker.build_chunks(pages))
        ann = await self._annotate_chunks(raw_chunks)
        await self._embed_chunks(ann)
        docs = self._prepare_docs(ann)
        flags = self._search.upload_documents(index_name, docs)
        succeeded = sum(1 for f in flags if f)
        return {
            "file": file_name,
            "status": "ok" if succeeded == len(flags) else "partial" if succeeded > 0 else "fail",
            "chunks": len(raw_chunks),
            "annotated": len(ann),
            "indexed": succeeded,
        }

    async def index_folder(
        self, folder: str, pattern: str = "*.pdf", max_pdf_concurrency: int = 2
    ) -> List[Dict[str, Any]]:
        pdf_files = sorted(glob.glob(os.path.join(folder, pattern)))
        if not pdf_files:
            logger.warning("Nenhum PDF encontrado em %s", folder)
            return []
        sem = asyncio.Semaphore(max_pdf_concurrency)
        results: List[Dict[str, Any]] = []

        async def worker(path: str):
            async with sem:
                try:
                    res = await self.index_pdf(path)
                except (ValueError, RuntimeError, OSError) as exc:  # pragma: no cover
                    res = {"file": os.path.basename(path), "status": "error", "error": str(exc)}
                results.append(res)

        await asyncio.gather(*(worker(p) for p in pdf_files))
        return results


# --------------------------------------------------------------------------------------
# Script Entrypoint
# --------------------------------------------------------------------------------------


async def _main() -> None:  # pragma: no cover
    # Setup file logging to save logs locally
    file_handler = logging.FileHandler("app.log", mode="a")
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info("Loading configuration from environment")
    config = AppConfig.from_env()
    if not config.pdf_folder:
        logger.error("PDF_FOLDER is not defined in the .env file")
        raise SystemExit("Defina PDF_FOLDER no .env para executar.")

    logger.info("Initializing PDFReaderService")
    pdf_reader = PDFReaderService()

    logger.info("Initializing SlidingWindowChunker")
    chunker = SlidingWindowChunker(window_size=3, overlapping=False)

    logger.info("Initializing EmbeddingService")
    embedding = EmbeddingService(config)

    logger.info("Initializing SearchIndexService")
    search = SearchIndexService(config)

    logger.info("Initializing ChunkAnnotator")
    annotator = ChunkAnnotator(config)

    logger.info("Creating or updating Azure Search index '%s'", config.pdf_index_name)
    search.create_or_update_index(config.pdf_index_name)

    logger.info("Initializing DocumentIndexer")
    indexer = DocumentIndexer(config, pdf_reader, chunker, embedding, search, annotator)

    logger.info("Starting indexing folder %s", config.pdf_folder)
    results = await indexer.index_folder(config.pdf_folder)

    logger.info("Indexing process completed. Resumo: %s", results)
    # Ensure all logging messages are flushed and file handlers are closed
    for handler in logger.handlers:
        handler.flush()
        handler.close()
    logging.shutdown()


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(_main())
