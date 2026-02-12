from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Type

from src import logger
from src.config.settings import CosmosSettings


class CosmosPersistenceError(RuntimeError):
    """Raised when persisting an item to Cosmos DB fails."""


@dataclass
class CosmosDocumentStore:
    """Thin async wrapper around Azure Cosmos DB for ingest snapshots."""

    settings: CosmosSettings
    credential: Optional[Any] = None
    _client: Any = field(default=None, init=False)
    _container: Optional[Any] = field(default=None, init=False)
    _cosmos_error_cls: Optional[Type[Exception]] = field(default=None, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def _get_container(self):
        if self._container is not None:
            return self._container
        async with self._lock:
            if self._container is not None:
                return self._container
            if (
                not self.settings.endpoint
                or not self.settings.database_name
                or not self.settings.container_name
            ):
                raise CosmosPersistenceError("Cosmos DB configuration is incomplete.")
            CosmosClient, cosmos_error_cls = self._import_cosmos_sdk()
            credential = self.credential or self._resolve_default_credential()
            self._client = CosmosClient(
                url=self.settings.endpoint, credential=credential
            )
            self._cosmos_error_cls = cosmos_error_cls
            database_client = self._client.get_database_client(
                self.settings.database_name
            )
            self._container = database_client.get_container_client(
                self.settings.container_name
            )
            logger.debug(
                "Initialized Cosmos DB container '%s/%s'",
                self.settings.database_name,
                self.settings.container_name,
            )
        return self._container

    def _import_cosmos_sdk(self) -> tuple[Any, Type[Exception]]:
        try:
            from azure.cosmos.aio import CosmosClient  # type: ignore
            from azure.cosmos.exceptions import CosmosHttpResponseError  # type: ignore
        except ImportError as exc:  # pragma: no cover - dependency missing
            raise CosmosPersistenceError(
                "azure-cosmos package is required to use CosmosDocumentStore"
            ) from exc
        return CosmosClient, CosmosHttpResponseError

    def _resolve_default_credential(self) -> Any:
        try:
            from azure.identity.aio import DefaultAzureCredential  # type: ignore
        except ImportError as exc:  # pragma: no cover - dependency missing
            raise CosmosPersistenceError(
                "azure-identity package is required when COSMOS_DB_KEY is not set"
            ) from exc

        # Prefer command-line authenticated context (Azure CLI / PowerShell) while
        # keeping other non-interactive fallbacks enabled. Interactive browser
        # prompts are disabled so long-running ingest jobs do not stall waiting
        # for user input.
        credential = DefaultAzureCredential(
            exclude_interactive_browser_credential=True,
            exclude_cached_token_credential=True,
        )
        logger.debug(
            "Initialized DefaultAzureCredential for Cosmos access (CLI context preferred)"
        )
        return credential

    async def save_document(self, document: dict[str, Any]) -> str:
        container: Any = await self._get_container()
        payload = dict(document)
        payload.setdefault(
            "id", document.get("id") or document.get("document_id") or uuid.uuid4().hex
        )
        try:
            await container.upsert_item(payload)
        except Exception as exc:  # pragma: no cover - network dependent
            if self._cosmos_error_cls and isinstance(exc, self._cosmos_error_cls):
                logger.error("Failed to persist ingest snapshot in Cosmos DB: %s", exc)
                raise CosmosPersistenceError(
                    "Failed to persist ingest snapshot"
                ) from exc
            raise
        return payload["id"]

    async def load_document(self, document_id: str) -> Optional[dict[str, Any]]:
        container: Any = await self._get_container()
        try:
            partition_key_value = document_id
            if self.settings.partition_key:
                # If partition key path is provided (e.g., "/document_path"), best effort query.
                if self.settings.partition_key.strip("/").lower() == "id":
                    partition_key_value = document_id
                else:
                    partition_key_value = None
            if partition_key_value is not None:
                try:
                    item = await container.read_item(
                        item=document_id, partition_key=partition_key_value
                    )
                    return item
                except Exception:
                    # Fallback to query below
                    pass
            query = "SELECT * FROM c WHERE c.id = @id"
            results = (
                container.read_all_items()
                if not hasattr(container, "query_items")
                else container.query_items(
                    query=query,
                    parameters=[{"name": "@id", "value": document_id}],
                    enable_cross_partition_query=True,
                )
            )
            if hasattr(results, "__aiter__"):
                async for item in results:  # type: ignore[attr-defined]
                    return item
            else:
                for item in results:  # pragma: no cover - sync iterator fallback
                    return item
        except Exception as exc:  # pragma: no cover - network dependent
            if self._cosmos_error_cls and isinstance(exc, self._cosmos_error_cls):
                logger.warning(
                    "Failed to load ingest snapshot %s from Cosmos DB: %s",
                    document_id,
                    exc,
                )
            else:
                logger.debug(
                    "Non-Cosmos error while loading ingest snapshot %s: %s",
                    document_id,
                    exc,
                )
        return None

    async def close(self) -> None:
        if self._client is not None:
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                maybe_result = close_fn()
                if asyncio.iscoroutine(maybe_result):
                    await maybe_result
            self._client = None
            self._container = None
            self._cosmos_error_cls = None


def make_cosmos_store(
    settings: Optional[CosmosSettings] = None,
) -> Optional[CosmosDocumentStore]:
    """Factory that builds a CosmosDocumentStore when configuration is present."""

    cosmos_settings = settings or CosmosSettings()
    if (
        not cosmos_settings.endpoint
        or not cosmos_settings.database_name
        or not cosmos_settings.container_name
    ):
        logger.warning("Cosmos DB settings incomplete; skipping store creation")
        return None
    try:  # pragma: no cover - optional dependency
        __import__("azure.cosmos.aio")
    except ImportError:
        logger.warning(
            "azure-cosmos package not available; skipping Cosmos store creation"
        )
        return None
    return CosmosDocumentStore(settings=cosmos_settings)
