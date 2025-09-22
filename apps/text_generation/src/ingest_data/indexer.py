from __future__ import annotations

import re
import json
import logging
from typing import Any, Dict, List, Optional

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
    AzureOpenAIVectorizerParameters
)

from azure.core.exceptions import HttpResponseError
from azure.identity.aio import DefaultAzureCredential
from semantic_kernel.agents import AzureAIAgent, AzureAIAgentSettings, AzureAIAgentThread  # pylint: disable=no-name-in-module

from src.config.settings import AppSettings
from src.domain.prompts import ANNOTATION_SYSTEM_PROMPT


load_dotenv(find_dotenv())
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class SearchIndexService:

    def __init__(self, config: AppSettings):
        self._config = config
        self._cred = (
            AzureKeyCredential(self._config.azure_foundry_key) if self._config.azure_foundry_key else None
        )

    def _index_client(self) -> SearchIndexClient:
        if not self._cred:
            raise RuntimeError("Credencial de busca ausente")
        return SearchIndexClient(
            endpoint=self._config.search.endpoint, credential=self._cred
        )

    def _search_client(self, index_name: str) -> SearchClient:
        if not self._cred:
            raise RuntimeError("Credencial de busca ausente")
        return SearchClient(
            endpoint=self._config.search.endpoint,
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
                        resource_url=self._config.search.embedding_vectorizer_endpoint,
                        model_name=self._config.search.embedding_vectorizer_model,
                        deployment_name=self._config.search.embedding_vectorizer_deployment,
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

    def index_documents(self, index_name: str, documents: List[Dict[str, Any]]) -> List[bool]:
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


class AgenticIndexer:
    """
    A helper class that delegates to a Semantic Kernel chat completion agent to
    produce cleaned and classified chunk annotations.

    The annotator wraps the Kernel agent and exposes a single async ``annotate``
    method that accepts a chunk dict and returns a structured annotation dict or
    ``None`` in case of failure to obtain or parse a valid response.
    """
    def __init__(self, config: AppSettings):
        self._agent: AzureAIAgent
        self.agent_settings = AzureAIAgentSettings(
            model_deployment_name=config.foundry.chat_model,
            endpoint=config.foundry.foundry_endpoint
        )

    async def _get_or_create_agent(self, agent_id: Optional[str] = None) -> None:
        if getattr(self, "_agent", None) is not None:
            return

        async with DefaultAzureCredential() as creds, AzureAIAgent.create_client(credential=creds) as client:
            if agent_id:
                try:
                    definitions = await client.agents.get_agent(agent_id=agent_id)
                    self._agent = AzureAIAgent(client=client, definition=definitions)
                    return
                except Exception as exc:  # pragma: no cover
                    logger.warning("Erro carregando agente %s: %s — criando agente de anotação", agent_id, exc)
            try:
                annotation_definitions = await client.agents.create_agent(
                    model=self.agent_settings.model_deployment_name,
                    name="annotation_agent",
                    instructions=ANNOTATION_SYSTEM_PROMPT
                )
                self._agent = AzureAIAgent(client=client, definition=annotation_definitions)
            except Exception as exc:  # pragma: no cover
                logger.error("Erro criando agente de anotação: %s", exc)

    async def annotate(self, chunk: dict[str, Any]) -> Optional[dict[str, Any]]:
        thread: AzureAIAgentThread
        await self._get_or_create_agent()
        user_prompt = json.dumps(
            {
                "chunk": chunk.get("raw", "")
            }, ensure_ascii=False
        )
        out_text = ""
        try:
            async for msg in self._agent.invoke(messages=[]):
                if msg.content.content:
                    out_text += msg.content.content
        except (ValueError, RuntimeError, OSError) as exc:  # pragma: no cover
            logger.error("Erro invocando agente: %s", exc)
            return None
        cleaned = out_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9]*", "", cleaned).strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
        try:
            data = json.loads(cleaned)
            if not all(k in data for k in ("chunk_clean", "language_concept", "topic")):
                raise ValueError("Campos obrigatórios ausentes")
            data["chunk_id"] = chunk["chunk_id"]
            data["file_name"] = chunk.get("file_name")
            data["page_number"] = chunk.get("page_number")
            return data
        except (ValueError, json.JSONDecodeError) as exc:  # pragma: no cover
            logger.warning("Falha parse anotação %s: %s", chunk.get("chunk_id"), exc)
            return None
