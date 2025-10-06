import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[2]))

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from src.ingest_data.chunker import DocumentChunkingPlugin, SemanticChunker


class StubCosmosStore:
    def __init__(self) -> None:
        self.saved_snapshot: dict[str, Any] | None = None
        self.saved_chunk_batch: dict[str, Any] | None = None
        self._storage: dict[str, dict[str, Any]] = {}

    async def save_document(self, snapshot: dict[str, Any]) -> str:  # pragma: no cover - simple stub
        doc_id = snapshot.get("id") or snapshot.get("document_id") or "stub-id"
        self._storage[doc_id] = snapshot
        if snapshot.get("type") == "chunk_batch":
            self.saved_chunk_batch = snapshot
        else:
            self.saved_snapshot = snapshot
        return doc_id

    async def load_document(self, document_id: str) -> dict[str, Any] | None:  # pragma: no cover - simple stub
        return self._storage.get(document_id)


@pytest.mark.asyncio
async def test_pipeline_ingest_document_persists_snapshot_and_returns_minimal(tmp_path: Path) -> None:
    sample_text = "This is the first sentence. This is the second sentence with more words."
    document_path = tmp_path / "sample.txt"
    document_path.write_text(sample_text, encoding="utf-8")
    stub_store = StubCosmosStore()
    plugin = DocumentChunkingPlugin(
        chunker=SemanticChunker(window_size=1, overlapping=False),
        words_per_page=50,
        cosmos_store=None,
    )
    plugin._cosmos_store = stub_store  # type: ignore[assignment]

    result = await plugin.pipeline_ingest_document(
        document_path=str(document_path),
        file_type="text",
        max_summary_ratio=0.4,
    )

    assert "document_id" in result
    assert result["pages"] == 1
    assert result["max_summary_ratio"] == 0.4
    assert stub_store.saved_snapshot is not None
    assert result["page_summaries"] == stub_store.saved_snapshot["page_summaries"]
    assert stub_store.saved_snapshot["document_path"] == str(document_path)
    assert stub_store.saved_snapshot["retained_pages_count"] == 1
    assert stub_store.saved_snapshot["page_summaries"]

    payload = dict(result)
    stage2 = await plugin.pipeline_build_chunks(json.dumps(payload))
    assert stage2["chunks_count"] == 1
    assert stage2["chunk_batch_id"] is not None
    assert stage2["source_name"] == stub_store.saved_snapshot["source_name"]
    assert stub_store.saved_chunk_batch is not None
    assert stub_store.saved_chunk_batch["chunks_count"] == 1
