from __future__ import annotations

"""Stage two: embedding generation and Azure AI Search indexing."""

import logging
from typing import Any, Iterable, List, Optional

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    AzureOpenAIVectorizer,
    AzureOpenAIVectorizerParameters,
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    VectorSearch,
    VectorSearchProfile,
)

from src.config.settings import AppSettings
from src.domain.models import AggregatedChunk
from src.ingest_data.embed import EmbeddingService

logger = logging.getLogger(__name__)


def _search_credential(settings: AppSettings) -> Any:
    key = settings.search.azure_search_key
    if key:
        return AzureKeyCredential(key)
    return DefaultAzureCredential()


class SearchIndexService:
    """Thin wrapper around SearchIndexClient/SearchClient."""

    def __init__(self, settings: AppSettings) -> None:
        if not settings.search.endpoint:
            raise RuntimeError("Azure Search endpoint not configured")
        self._settings = settings
        credential = _search_credential(settings)
        self._index_client = SearchIndexClient(endpoint=settings.search.endpoint, credential=credential)
        self._search_client: Optional[SearchClient] = None
        self._credential = credential

    @property
    def index_name(self) -> str:
        return self._settings.search.index_name

    def _ensure_search_client(self) -> SearchClient:
        if self._search_client is None:
            self._search_client = SearchClient(
                endpoint=self._settings.search.endpoint,
                index_name=self.index_name,
                credential=self._credential,
            )
        return self._search_client

    def create_or_update_index(self) -> None:
        fields = [
            SearchField(
                name="chunk_id",
                type=SearchFieldDataType.String,
                key=True,
                filterable=True,
                sortable=True,
            ),
            SearchField(
                name="chunk_reference",
                type=SearchFieldDataType.String,
                filterable=True,
                retrievable=True,
            ),
            SearchField(
                name="chunk_topic",
                type=SearchFieldDataType.Collection(SearchFieldDataType.String),
                searchable=True,
                filterable=True,
                facetable=True,
                retrievable=True,
            ),
            SearchField(
                name="chunk_files",
                type=SearchFieldDataType.Collection(SearchFieldDataType.String),
                filterable=True,
                facetable=True,
                retrievable=True,
            ),
            SearchableField(
                name="language",
                type=SearchFieldDataType.String,
                filterable=True,
                facetable=True,
                retrievable=True,
            ),
            SearchableField(
                name="chunk_summary",
                type=SearchFieldDataType.String,
                searchable=True,
                retrievable=True,
            ),
            SearchableField(
                name="chunk_content",
                type=SearchFieldDataType.String,
                searchable=True,
                retrievable=True,
            ),
            SearchField(
                name="vector",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                retrievable=True,
                dimensions=self._settings.embedding_dimensions,
                vector_search_dimensions=self._settings.embedding_dimensions,
                vector_search_profile_name="underlyingHnswProfile",
            ),
        ]
        vector_search = VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="underlyingHnsw")],
            profiles=[VectorSearchProfile(name="underlyingHnswProfile", algorithm_configuration_name="underlyingHnsw")],
            vectorizers=[
                AzureOpenAIVectorizer(
                    vectorizer_name="myVectorizer",
                    parameters=self._build_vectorizer_parameters(),
                )
            ],
        )
        semantic = SemanticSearch(
            configurations=[
                SemanticConfiguration(
                    name="semantics",
                    prioritized_fields=SemanticPrioritizedFields(
                        content_fields=[SemanticField(field_name="chunk_content")],
                        title_field=SemanticField(field_name="chunk_summary"),
                        keywords_fields=[],
                    ),
                )
            ]
        )
        index = SearchIndex(
            name=self.index_name,
            fields=fields,
            vector_search=vector_search,
            semantic_search=semantic,
        )
        try:
            self._index_client.create_or_update_index(index)
            logger.info("Azure Search index '%s' ensured", self.index_name)
        except HttpResponseError as exc:  # pragma: no cover
            logger.error("Failed to create/update index %s: %s", self.index_name, exc)

    def upload_documents(self, documents: Iterable[dict[str, Any]]) -> List[bool]:
        client = self._ensure_search_client()
        try:
            response = client.upload_documents(list(documents))
            return [getattr(result, "succeeded", False) for result in response]
        except HttpResponseError as exc:  # pragma: no cover
            logger.error("Failed to upload documents: %s", exc)
            return []

    def _build_vectorizer_parameters(self) -> AzureOpenAIVectorizerParameters:
        params: dict[str, Any] = {
            "resource_url": self._settings.search.embedding_vectorizer_endpoint,
            "api_key": self._settings.azure_foundry_key,
        }
        model = self._settings.search.embedding_vectorizer_model
        if model:
            params["model_name"] = model
            params["deployment_name"] = model
        return AzureOpenAIVectorizerParameters(**params)


class SearchVectorIndexer:
    """Coordinates embedding generation and search upload."""

    def __init__(self, settings: AppSettings, embedding_service: Optional[EmbeddingService] = None) -> None:
        self._settings = settings
        self._embedding = embedding_service or EmbeddingService(settings)
        self._search_service = SearchIndexService(settings)

    async def index_chunks(self, chunks: Iterable[AggregatedChunk]) -> List[bool]:
        self._search_service.create_or_update_index()
        payloads: list[dict[str, Any]] = []
        for chunk in chunks:
            vector = await self._embedding.embed(chunk.chunk_content)
            payloads.append(chunk.to_search_document(vector, self._search_service.index_name))
        return self._search_service.upload_documents(payloads)
