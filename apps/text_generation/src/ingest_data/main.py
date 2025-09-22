"""Ingestão e indexação de PDFs usando Semantic Kernel para anotação de chunks.

Fluxo:
  1. Ler páginas do PDF
  2. Agrupar em janelas de 3 páginas (sem overlap)
  3. Agente (Semantic Kernel) limpa e classifica cada chunk retornando JSON
  4. Gerar embedding via Azure AI Inference
  5. Indexar no Azure AI Search (texto + vetor)

Doctest examples (pure-Python and do not call external services):

>>> chunker = SlidingWindowChunker(window_size=3, overlapping=False)
>>> pages = ['p1','p2','p3','p4','p5']
>>> chunks = chunker.build_chunks(pages)
>>> len(chunks)
2
>>> (chunks[0]['start_page'], chunks[0]['end_page'])
(1, 3)
>>> (chunks[1]['start_page'], chunks[1]['end_page'])
(4, 5)
>>> prepared = SlidingWindowChunker.prepare_batch('file.pdf', chunks)
>>> all(c['file_name'] == 'file.pdf' for c in prepared)
True
>>> prepared[0]['page_number']
'1-3'
>>> # DocumentIndexer._prepare_docs maps annotation fields into indexable documents
>>> idx = DocumentIndexer.__new__(DocumentIndexer)
>>> docs = idx._prepare_docs([{
...     'chunk_id': 'c1', 'file_name': 'f', 'page_number': '1-1',
...     'chunk_clean': 'text','language_concept':'lc','topic':'t','vector':[1,2]
... }])
>>> docs[0]['chunk_id']
'c1'
"""

from __future__ import annotations

import asyncio
import logging

from dotenv import find_dotenv, load_dotenv



load_dotenv(find_dotenv())
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)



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
