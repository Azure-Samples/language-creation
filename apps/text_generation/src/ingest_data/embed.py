from __future__ import annotations

import os
import re
import json
import glob
import asyncio
import logging
from typing import Any, Dict, List, Optional, Sequence

from dotenv import find_dotenv, load_dotenv
from pypdf import PdfReader

import semantic_kernel as sk
from semantic_kernel.agents import ChatCompletionAgent  # pylint: disable=no-name-in-module
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.connectors.ai import FunctionChoiceBehavior
from semantic_kernel.functions.kernel_arguments import KernelArguments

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
from azure.ai.inference import EmbeddingsClient
from azure.core.exceptions import HttpResponseError

load_dotenv(find_dotenv())
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class EmbeddingService:
    def __init__(self, config: AppConfig):
        self._config = config
        self._client: Optional[EmbeddingsClient] = None
        try:
            if config.embedding_endpoint and config.azure_foundry_key:
                self._client = EmbeddingsClient(
                    endpoint=config.embedding_endpoint,
                    credential=AzureKeyCredential(config.azure_foundry_key),
                )
        except (HttpResponseError, ValueError, OSError) as exc:  # pragma: no cover
            logger.warning("Falha inicializando EmbeddingsClient: %s", exc)
            self._client = None

    async def embed(self, text: str) -> List[float]:
        if not text or not self._client:
            return [0.0] * self._config.embedding_dimensions

        def _call_sync() -> List[float]:
            try:
                resp = self._client.embed(model=self._config.embedding_model, input=[text])  # type: ignore[attr-defined]
                raw_vec = list(resp.data[0].embedding)  # type: ignore[index]
                vec: List[float] = [float(v) for v in raw_vec]
                dims = self._config.embedding_dimensions
                if len(vec) < dims:
                    vec.extend([0.0] * (dims - len(vec)))
                elif len(vec) > dims:
                    vec = vec[:dims]
                return vec
            except (HttpResponseError, ValueError, OSError) as exc:  # pragma: no cover
                logger.error("Erro gerando embedding: %s", exc)
                return [0.0] * self._config.embedding_dimensions

        return await asyncio.to_thread(_call_sync)
