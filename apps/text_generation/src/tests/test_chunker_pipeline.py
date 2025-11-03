import re
import sys
from pathlib import Path
from typing import Iterable, List

sys.path.append(str(Path(__file__).resolve().parents[2]))

import pytest

try:  # pragma: no cover - optional dependency gate
    from src.domain.models import AggregatedChunk
except ModuleNotFoundError:  # pragma: no cover
    pytest.skip("pydantic not available", allow_module_level=True)

from src.ingest_data.chunking import InstructionalChunkSynthesizer
from src.ingest_data.document_reader import PageSlice
from src.ingest_data.indexer import TwoStageIndexer


class StubModelClient:
    def __init__(self, responses: List[List[AggregatedChunk]]) -> None:
        self._responses = responses

    async def propose_chunks(self, request):  # type: ignore[override]
        return self._responses.pop(0)


class StubRepository:
    def __init__(self) -> None:
        self.saved: list[AggregatedChunk] = []

    async def list_chunks(self) -> List[AggregatedChunk]:
        return list(self.saved)

    async def save_chunk(self, chunk: AggregatedChunk) -> None:
        self.saved.append(chunk)

    async def close(self) -> None:  # pragma: no cover - nothing to cleanup
        return None


class StubReader:
    def __init__(self, pages: List[PageSlice]) -> None:
        self._pages = pages

    def read(self, path):  # type: ignore[override]
        return list(self._pages)


class StubVectorIndexer:
    def __init__(self) -> None:
        self.indexed: list[AggregatedChunk] = []

    async def index_chunks(self, chunks: Iterable[AggregatedChunk]):
        collected = list(chunks)
        self.indexed.extend(collected)
        return [True for _ in collected]


class DummySettings:
    pass


@pytest.mark.asyncio
async def test_synthesizer_merges_continuation() -> None:
    extension = AggregatedChunk(
        chunk_id="b",
        chunk_topic=["sintaxe"],
        chunk_files=["doc.pdf"],
        chunk_summary="Explicar passo 2",
        chunk_content="Continuação: aplicar o sufixo em contexto verbal.",
        language="matis",
    )
    model_client = StubModelClient([[extension]])
    synthesizer = InstructionalChunkSynthesizer(model_client)  # type: ignore[arg-type]
    existing = [
        AggregatedChunk(
            chunk_id="a",
            chunk_topic=["SINTAXE"],
            chunk_files=["doc.pdf"],
            chunk_summary="Passo 1",
            chunk_content="Passo 1: apresentar a raiz verbal.",
            language="matis",
        )
    ]
    result = await synthesizer.synthesize(
        "doc.pdf",
        [PageSlice(number=1, text="...")],
        existing,
        language="matis",
    )
    assert len(result) == 1
    assert "Continu" in result[0].chunk_content
    assert len(result[0].chunk_topic) == 1
    assert result[0].chunk_id == "a"


@pytest.mark.asyncio
async def test_two_stage_indexer_orchestrates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chunk = AggregatedChunk(
        chunk_id="x",
        chunk_topic=["MORFOLOGIA"],
        chunk_files=["sample.pdf"],
        chunk_summary="Como anexar sufixos",
        chunk_content="Descrever como anexar sufixos ao radical.",
        language="matis",
    )
    model_client = StubModelClient([[chunk]])
    synthesizer = InstructionalChunkSynthesizer(model_client)  # type: ignore[arg-type]
    repository = StubRepository()
    vector_indexer = StubVectorIndexer()
    reader = StubReader([PageSlice(number=1, text="Texto instrutivo")])

    settings = DummySettings()
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    indexer = TwoStageIndexer(
        settings=settings,  # type: ignore[arg-type]
        reader=reader,  # type: ignore[arg-type]
        synthesizer=synthesizer,
        repository=repository,  # type: ignore[arg-type]
        vector_indexer=vector_indexer,  # type: ignore[arg-type]
        language="matis",
    )

    result = await indexer.index([str(pdf_path)])
    assert result[0].chunk_id == "x"
    assert repository.saved
    assert vector_indexer.indexed


def test_to_search_document_normalizes_key() -> None:
    chunk = AggregatedChunk(
        chunk_id="abc:def:ghi",
        chunk_topic=["semantica"],
        chunk_files=["doc.pdf"],
        chunk_summary="Resumo",
        chunk_content="Conteudo",
        language="matis",
    )
    document = chunk.to_search_document([0.0, 1.0], "index")
    assert document["chunk_reference"] == "abc:def:ghi"
    assert document["chunk_id"] != chunk.chunk_id
    assert re.fullmatch(r"[0-9A-Za-z_.-]+", document["chunk_id"]) is not None


def test_to_search_document_preserves_safe_id() -> None:
    chunk = AggregatedChunk(
        chunk_id="safe-token",
        chunk_topic=["semantica"],
        chunk_files=["doc.pdf"],
        chunk_summary="Resumo",
        chunk_content="Conteudo",
        language="matis",
    )
    document = chunk.to_search_document([0.0], "index")
    assert document["chunk_id"] == "safe-token"
    assert document["chunk_reference"] == "safe-token"
