from __future__ import annotations

"""Persistence helpers for aggregated chunks and translations."""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.domain.models import AggregatedChunk
from src.domain.cosmos_store import CosmosDocumentStore, CosmosPersistenceError, make_cosmos_store
from src.config.settings import AppSettings, CosmosSettings

logger = logging.getLogger(__name__)


@dataclass
class DialogueHistory:
    """Aggregate of persisted dialogue activity for resuming workflows."""

    dialogue_id: str
    events: List[Dict[str, Any]] = field(default_factory=list)
    iterations: List[Dict[str, Any]] = field(default_factory=list)
    result: Optional[Dict[str, Any]] = None

    @property
    def latest_iteration(self) -> Optional[Dict[str, Any]]:
        if not self.iterations:
            return None
        return max(
            self.iterations,
            key=lambda item: (
                item.get("iteration", 0),
                item.get("ts", 0),
                item.get("ts_ns", 0),
                item.get("id", ""),
            ),
        )

    @property
    def latest_status(self) -> Optional[str]:
        latest = self.latest_iteration
        if latest:
            status = latest.get("status")
            if status:
                return str(status).lower()
        if self.result:
            payload = self.result.get("result") or {}
            if payload:
                return "aceito" if payload.get("aceito", True) else "rejeitado"
        return None

    @property
    def accepted_result(self) -> Optional[Dict[str, Any]]:
        if not self.result:
            return None
        payload = self.result.get("result")
        if isinstance(payload, dict):
            return payload
        return None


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

    async def list_results(self, only_accepted: bool = True) -> List[Dict[str, Any]]:
        if not self._store:
            return []
        try:
            container: Any = await self._store._get_container()  # type: ignore[attr-defined]
        except CosmosPersistenceError as exc:  # pragma: no cover - network dependent
            logger.warning(
                "Failed to access Cosmos container for %s when listing results: %s",
                self._language,
                exc,
            )
            return []

        filters = "c.type = 'translation_result'"
        params: List[Dict[str, Any]] = []
        query = f"SELECT * FROM c WHERE {filters}"

        async def _collect(iterator: Any) -> Optional[List[Dict[str, Any]]]:
            items_local: List[Dict[str, Any]] = []
            try:
                if hasattr(iterator, "__aiter__"):
                    async for item in iterator:  # type: ignore[attr-defined]
                        items_local.append(item)
                else:  # pragma: no cover - sync iterator fallback
                    for item in iterator:
                        items_local.append(item)
            except TypeError as exc:
                message = str(exc).lower()
                if "enable_cross_partition_query" in message:
                    return None
                raise
            return items_local

        query_kwargs: Dict[str, Any] = {}
        if params:
            query_kwargs["parameters"] = params

        iterators: List[Any] = []
        try:
            iterators.append(
                container.query_items(
                    query=query,
                    enable_cross_partition_query=True,
                    **query_kwargs,
                )
            )
        except TypeError:  # pragma: no cover - older SDKs may reject kwargs
            pass

        if not iterators:
            iterators.append(container.query_items(query=query, **query_kwargs))

        items: Optional[List[Dict[str, Any]]] = None
        for iterator in iterators:
            try:
                items = await _collect(iterator)
            except Exception as exc:  # pragma: no cover - network dependent
                cosmos_error_cls = getattr(self._store, "_cosmos_error_cls", None)
                if cosmos_error_cls and isinstance(exc, cosmos_error_cls):
                    logger.warning(
                        "Cosmos query failed while listing results for %s: %s",
                        self._language,
                        exc,
                    )
                    return []
                logger.debug(
                    "Unexpected error listing translation results for %s: %s",
                    self._language,
                    exc,
                )
                return []
            if items is None:
                continue
            break

        if items is None:
            try:
                fallback_iterator = container.query_items(query=query, **query_kwargs)
            except Exception as exc:  # pragma: no cover - network dependent
                cosmos_error_cls = getattr(self._store, "_cosmos_error_cls", None)
                if cosmos_error_cls and isinstance(exc, cosmos_error_cls):
                    logger.warning(
                        "Cosmos query failed while listing results for %s: %s",
                        self._language,
                        exc,
                    )
                else:
                    logger.debug(
                        "Unexpected error listing translation results for %s: %s",
                        self._language,
                        exc,
                    )
                return []
            items = await _collect(fallback_iterator)
            if items is None:
                logger.warning(
                    "Failed to retrieve translation results for %s due to incompatible SDK options",
                    self._language,
                )
                return []

        results: List[Dict[str, Any]] = []
        for item in items:
            payload = item.get("result") if isinstance(item, dict) else None
            if not isinstance(payload, dict):
                continue
            if only_accepted and not bool(payload.get("aceito", False)):
                continue
            payload.setdefault("idioma", self._language)
            results.append(payload)
        return results

    async def close(self) -> None:
        if self._store:
            await self._store.close()

    async def load_dialogue_history(self, dialogue_id: str) -> DialogueHistory:
        history = DialogueHistory(dialogue_id=dialogue_id)
        if not self._store:
            return history
        try:
            container: Any = await self._store._get_container()  # type: ignore[attr-defined]
        except CosmosPersistenceError as exc:  # pragma: no cover - network dependent
            logger.warning(
                "Failed to access Cosmos container for %s/%s: %s",
                self._language,
                dialogue_id,
                exc,
            )
            return history

        query = "SELECT * FROM c WHERE c.dialogue_id = @dialogue_id ORDER BY c.ts"
        params = [{"name": "@dialogue_id", "value": dialogue_id}]
        try:
            iterator = container.query_items(
                query=query,
                parameters=params,
                enable_cross_partition_query=True,
            )
        except TypeError:  # pragma: no cover - fallback for older SDKs
            iterator = container.query_items(query=query, parameters=params)

        items: List[Dict[str, Any]] = []
        try:
            if hasattr(iterator, "__aiter__"):
                async for item in iterator:  # type: ignore[attr-defined]
                    items.append(item)
            else:
                for item in iterator:  # pragma: no cover - sync iterator fallback
                    items.append(item)
        except Exception as exc:  # pragma: no cover - network dependent
            cosmos_error_cls = getattr(self._store, "_cosmos_error_cls", None)
            if cosmos_error_cls and isinstance(exc, cosmos_error_cls):
                logger.warning(
                    "Cosmos query failed for %s/%s: %s",
                    self._language,
                    dialogue_id,
                    exc,
                )
            else:
                logger.debug(
                    "Unexpected error reading dialogue %s/%s history: %s",
                    self._language,
                    dialogue_id,
                    exc,
                )
            return history

        items.sort(
            key=lambda doc: (
                doc.get("ts", 0),
                doc.get("ts_ns", 0),
                doc.get("id", ""),
            )
        )
        for item in items:
            doc_type = item.get("type")
            if doc_type == "translation_event":
                history.events.append(item)
            elif doc_type == "translation_iteration":
                history.iterations.append(item)
            elif doc_type == "translation_result":
                history.result = item
        return history

    def _build_document(
        self,
        doc_type: str,
        dialogue_id: str,
        extra: Dict[str, Any],
        deterministic_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        timestamp_ns = time.time_ns()
        doc_id = deterministic_id or f"evt::{dialogue_id}::{timestamp_ns}"
        base: Dict[str, Any] = {
            "id": doc_id,
            "type": doc_type,
            "language": self._language,
            "dialogue_id": dialogue_id,
            "ts": int(timestamp_ns // 1_000_000_000),
            "ts_ns": timestamp_ns,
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
