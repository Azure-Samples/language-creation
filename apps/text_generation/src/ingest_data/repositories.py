from __future__ import annotations

"""Persistence helpers for aggregated chunks and translations."""

import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from src.domain.models import AggregatedChunk
from src.domain.cosmos_store import CosmosDocumentStore, CosmosPersistenceError, make_cosmos_store
from src.config.settings import AppSettings, CosmosSettings

logger = logging.getLogger(__name__)


class CosmosChunkRepository:
    """Stores and retrieves aggregated chunks in Cosmos DB."""

    def __init__(self, settings: AppSettings) -> None:
        self._store: Optional[CosmosDocumentStore] = make_cosmos_store(settings.cosmos)

    @property
    def enabled(self) -> bool:
        return self._store is not None

    async def list_chunks(self) -> List[AggregatedChunk]:
        if not self._store:
            return []
        container: Any = await self._store._get_container()  # type: ignore[attr-defined]
        results: List[AggregatedChunk] = []
        try:
            query = "SELECT * FROM c WHERE c.type = 'aggregated_chunk'"
            try:
                iterator = container.query_items(query=query, enable_cross_partition_query=True)
                async for item in iterator:  # type: ignore[attr-defined]
                    self._append_chunk(results, item)
            except TypeError:  # older SDKs bubble this via aiohttp
                logger.debug("Query retry without enable_cross_partition_query flag")
                iterator = container.query_items(query=query)
                async for item in iterator:  # type: ignore[attr-defined]
                    self._append_chunk(results, item)
        except CosmosPersistenceError as exc:  # pragma: no cover - network
            logger.error("Failed to list aggregated chunks: %s", exc)
            return []
        except Exception as exc:  # pragma: no cover - network
            cosmos_error_cls = getattr(self._store, "_cosmos_error_cls", None)
            if cosmos_error_cls and isinstance(exc, cosmos_error_cls):
                logger.warning("Cosmos container not found or inaccessible: %s", exc)
            else:
                logger.error("Unexpected error listing aggregated chunks: %s", exc)
            return []
        return results

    def _append_chunk(self, results: List[AggregatedChunk], item: Any) -> None:
        try:
            results.append(AggregatedChunk(
                chunk_id=item.get("chunkId") or item.get("id"),
                chunk_topic=item.get("chunkTopic", []),
                chunk_files=item.get("chunkFiles", []),
                chunk_summary=item.get("chunkSummary", ""),
                chunk_content=item.get("chunkContent", ""),
                language=item.get("language", ""),
            ))
        except Exception as exc:
            logger.debug("Discarding malformed Cosmos item: %s", exc)

    async def save_chunk(self, chunk: AggregatedChunk) -> None:
        if not self._store:
            logger.debug("Cosmos store disabled; skipping chunk save for %s", chunk.chunk_id)
            return
        payload = chunk.to_cosmos_document()
        try:
            await self._store.save_document(payload)
        except CosmosPersistenceError as exc:  # pragma: no cover - network
            logger.error("Failed to persist chunk %s: %s", chunk.chunk_id, exc)

    async def close(self) -> None:
        if self._store:
            await self._store.close()


class CosmosTranslationRepository:
    """Stores translation agent activity and results per language container."""

    def __init__(self, settings: AppSettings, language: str) -> None:
        try:
            cosmos_settings = settings.cosmos.model_copy(update={"container_name": language})  # type: ignore[attr-defined]
        except AttributeError:  # pragma: no cover - pydantic <2 fallback
            cosmos_settings = CosmosSettings(
                endpoint=settings.cosmos.endpoint,
                database_name=settings.cosmos.database_name,
                container_name=language,
                key=settings.cosmos.key,
                partition_key=settings.cosmos.partition_key,
            )
        self._language = language
        self._store: Optional[CosmosDocumentStore] = make_cosmos_store(cosmos_settings)

    @property
    def enabled(self) -> bool:
        return self._store is not None

    async def append_agent_message(
        self,
        dialogue_id: str,
        agent_name: str,
        role: str,
        payload: Any,
    ) -> None:
        if not self._store:
            logger.debug(
                "Cosmos translation store disabled; skipping agent message for %s/%s",
                self._language,
                dialogue_id,
            )
            return
        document = self._build_document(
            doc_type="translation_event",
            dialogue_id=dialogue_id,
            extra={
                "agent_name": agent_name,
                "role": role,
                "payload": payload,
            },
        )
        await self._persist(document)

    async def append_iteration(
        self,
        dialogue_id: str,
        iteration: int,
        translator_payload: Any,
        reviewer_payload: Any,
        references: List[Dict[str, Any]],
        status: str,
    ) -> None:
        if not self._store:
            logger.debug(
                "Cosmos translation store disabled; skipping iteration for %s/%s",
                self._language,
                dialogue_id,
            )
            return
        document = self._build_document(
            doc_type="translation_iteration",
            dialogue_id=dialogue_id,
            extra={
                "iteration": iteration,
                "translator_payload": translator_payload,
                "reviewer_payload": reviewer_payload,
                "referencias_indexadas": references,
                "status": status,
            },
        )
        await self._persist(document)

    async def upsert_dialogue_result(self, dialogue_id: str, result: Dict[str, Any]) -> None:
        if not self._store:
            return
        document = self._build_document(
            doc_type="translation_result",
            dialogue_id=dialogue_id,
            extra={"result": result},
            deterministic_id=f"result::{dialogue_id}",
        )
        await self._persist(document)

    async def close(self) -> None:
        if self._store:
            await self._store.close()

    def _build_document(
        self,
        doc_type: str,
        dialogue_id: str,
        extra: Dict[str, Any],
        deterministic_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        doc_id = deterministic_id or f"evt::{dialogue_id}::{uuid.uuid4().hex}"
        base: Dict[str, Any] = {
            "id": doc_id,
            "type": doc_type,
            "language": self._language,
            "dialogue_id": dialogue_id,
            "ts": int(time.time()),
        }
        base.update(extra)
        return base

    async def _persist(self, document: Dict[str, Any]) -> None:
        try:
            await self._store.save_document(document)  # type: ignore[union-attr]
        except CosmosPersistenceError as exc:  # pragma: no cover - network dependent
            logger.error(
                "Failed to persist translation document %s (%s): %s",
                document.get("id"),
                self._language,
                exc,
            )
