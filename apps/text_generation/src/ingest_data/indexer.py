from __future__ import annotations

import logging
import os
from string import Template
from typing import Any, Dict, List, Optional

from dotenv import find_dotenv, load_dotenv

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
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
from azure.identity import DefaultAzureCredential
import semantic_kernel as sk
from semantic_kernel.agents import AgentThread, ChatCompletionAgent  # pylint: disable=no-name-in-module
from semantic_kernel.connectors.ai import FunctionChoiceBehavior
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.contents.utils.author_role import AuthorRole
from semantic_kernel.exceptions import AgentInvokeException
from semantic_kernel.functions.kernel_arguments import KernelArguments

from src.config.settings import AppSettings
from src.domain.prompts import ANNOTATION_SYSTEM_PROMPT
from src.ingest_data.chunker import SemanticChunker, DocumentChunkingPlugin
from domain.cosmos_store import make_cosmos_store
from src.ingest_data.retrieve import PDFLoader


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
            name=index_name,
            fields=fields,
            vector_search=vector_search,
            semantic_search=semantic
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

    This extended version additionally exposes a higher-level async
    `index_document` method which:
      - Loads a document from the local filesystem (or accepts text with page
        separators),
      - Splits the document into pages,
      - Produces per-page summaries and a page-level keep/remove decision,
      - Builds chunks from the pages (using SemanticChunker) and annotates them
        with the agent, and
      - Pushes the resulting annotated documents to Azure AI Search via
        SearchIndexService.

    The heuristics used for summarization and keep/remove decisions are
    conservative: summaries are at most half the original page length and a
    page is discarded if it contains essentially no informational text.

    Examples
    --------
    >>> # The following example is demonstrational and will not execute here
    >>> # because it depends on Azure credentials and the live agent. It shows
    >>> # the intended high-level call pattern.
    >>> # indexer = AgenticIndexer(AppSettings())
    >>> # asyncio.run(indexer.index_document('some_document.txt', 'my-index'))
    >>> None
    """

    def __init__(self, config: AppSettings):
        self._config = config
        self._search_service = SearchIndexService(config)
        self._service_id = "annotation"
        self._api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
        endpoint = config.foundry.openai_endpoint or config.foundry.foundry_endpoint
        if not endpoint:
            raise RuntimeError("Endpoint do Foundry/Azure OpenAI ausente")
        if not config.foundry.chat_model:
            raise RuntimeError("Modelo de chat da Azure OpenAI não configurado")
        self._endpoint = endpoint
        self._credential = DefaultAzureCredential()

    def _build_agent(self, chunker: SemanticChunker) -> ChatCompletionAgent:
        kernel = sk.Kernel()
        kernel.add_service(
            AzureChatCompletion(
                service_id=self._service_id,
                endpoint=self._endpoint,
                deployment_name=self._config.foundry.chat_model,
                api_version=self._api_version,
                credential=self._credential,
            )
        )
        kernel.add_plugin(DocumentChunkingPlugin(chunker=chunker, cosmos_store=make_cosmos_store()), "DocumentChunkingPlugin")
        kernel.add_plugin(PDFLoader(), "PDFLoader")

        settings = kernel.get_prompt_execution_settings_from_service_id(service_id=self._service_id)
        settings.function_choice_behavior = FunctionChoiceBehavior.Auto()

        return ChatCompletionAgent(
            kernel=kernel,
            name="annotation_agent",
            description="Anota chunks para indexação",
            instructions=ANNOTATION_SYSTEM_PROMPT,
            arguments=KernelArguments(settings=settings),
        )

    async def annotate(
            self,
            objective: str,
            files: dict[str, Any],
            agent_id: Optional[str] = None
        ) -> Optional[dict[str, Any]]:

        if agent_id:
            logger.warning("agent_id fornecido será ignorado ao usar ChatCompletionAgent")

        user_prompts: list[str] = [
            Template("""
            Você deve fazer a indexação do arquivo ${file} com o objetivo de ${objective}
            """).safe_substitute(file=file, objective=objective)
            for file in files.values()
        ]
        if not user_prompts:
            return None

        chunker = SemanticChunker()
        agent = self._build_agent(chunker)

        out_text = ""
        last_thread: AgentThread | None = None
        try:
            async for item in agent.invoke(messages=user_prompts):  #type: ignore
                message = item.message
                if message and message.role == AuthorRole.ASSISTANT:
                    content_text = message.content or ""
                    if content_text:
                        logger.info("Agente respondeu: %s", content_text)
                        out_text += content_text
                last_thread = item.thread
        except (ValueError, RuntimeError, OSError, AgentInvokeException) as exc:  # pragma: no cover
            logger.error("Erro invocando agente: %s", exc)
        except HttpResponseError as exc:  # pragma: no cover
            logger.error("Erro invocando agente: %s", exc)
        finally:
            if last_thread is not None:
                try:
                    await last_thread.delete()
                except AgentInvokeException as exc:  # pragma: no cover
                    logger.debug("Falha ao limpar thread do agente: %s", exc)

        cleaned = out_text.strip()
        if not cleaned:
            return None
        import json  # local import to avoid overhead if unused
        if (cleaned.startswith('{') and cleaned.endswith('}')) or (cleaned.startswith('[') and cleaned.endswith(']')):
            try:  # pragma: no cover - best effort
                return json.loads(cleaned)
            except Exception:  # Fallback to raw text container
                return {"raw": cleaned}
        return {"raw": cleaned}
