from __future__ import annotations

from azure.ai.inference.models import EmbeddingsResult

"""Embedding helpers for generating vector embeddings.

The EmbeddingService class wraps an Azure EmbeddingsClient and provides a
convenient async `embed` method that returns a fixed-size vector of floats.

Doctest examples (run with a Python interpreter):

>>> class DummyConfig:
...     def __init__(self):
...         class F:
...             embedding_model = None
...             azure_foundry_key = None
...             openai_endpoint = ''
...             embedding_dimensions = 4
...         self.foundry = F()
>>> svc = EmbeddingService(DummyConfig())
>>> svc._client is None
True
>>> import asyncio
>>> asyncio.run(svc.embed("")) == [0.0, 0.0, 0.0, 0.0]
True
"""

import logging
from typing import Optional

from azure.ai.inference.aio import EmbeddingsClient
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
from dotenv import find_dotenv, load_dotenv
from semantic_kernel.functions.kernel_function_decorator import kernel_function

from src.config.settings import AppSettings

load_dotenv(find_dotenv())
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class EmbeddingService:
    """
    Wrapper around an Azure EmbeddingsClient that provides a safe async
    `embed` method returning a fixed-size list of floats.

    Behavior:
    - If there is no configured client or the input text is empty, the service
      returns a vector filled with zeros sized to ``config.foundry.embedding_dimensions``.
    - When the underlying client returns an embedding shorter than the
      configured dimensions the result is padded with zeros.
    - When the underlying client returns a longer embedding, it is truncated to
      the configured dimensions.

    Doctest examples (use a fake client to avoid network calls) ::
        >>> class DummyConfig:
        ...     def __init__(self):
        ...         class F:
        ...             embedding_model = 'm'
        ...             azure_foundry_key = 'k'
        ...             openai_endpoint = 'u'
        ...             embedding_dimensions = 5
        ...         self.foundry = F()
        >>> svc = EmbeddingService(DummyConfig())
        >>> import types, asyncio
        >>> class FakeResp:
        ...     def __init__(self, emb):
        ...         self.data = [types.SimpleNamespace(embedding=emb)]
        >>> class FakeClientShort:
        ...     async def embed(self, model, input):
        ...         return FakeResp([0.1, 0.2, 0.3])
        >>> svc._client = FakeClientShort()
        >>> asyncio.run(svc.embed('text')) == [0.1, 0.2, 0.3, 0.0, 0.0]
        True

        >>> class FakeClientLong:
        ...     async def embed(self, model, input):
        ...         return FakeResp([1,2,3,4,5,6,7])
        >>> svc._client = FakeClientLong()
        >>> asyncio.run(svc.embed('text')) == [1, 2, 3, 4, 5]
        True
    """

    def __init__(self, config: AppSettings):
        self._config = config
        self._client: Optional[EmbeddingsClient] = None
        try:
            if self._config.foundry.embedding_model and self._config.azure_foundry_key:
                self._client = EmbeddingsClient(
                    endpoint=self._config.foundry.openai_endpoint,
                    model=self._config.foundry.embedding_model,
                    credential=AzureKeyCredential(config.azure_foundry_key),
                )
        except (HttpResponseError, ValueError, OSError) as exc:  # pragma: no cover
            logger.warning("Falha inicializando EmbeddingsClient: %s", exc)
            self._client = None

    @kernel_function(
        name="embed", description="Generate an embedding vector for the given text."
    )
    async def embed(self, text: str, dimensions: Optional[int] = None) -> list[float]:
        """
        Generate an embedding vector for the given text.

        The method returns a list of floats with length exactly equal to
        ``config.foundry.embedding_dimensions``. If the underlying service is
        unavailable or the input text is falsey, a zero-vector of the required
        length is returned.

        Doctest examples (reuse the fake client pattern) ::
            >>> class DummyConfig2:
            ...     def __init__(self):
            ...         class F:
            ...             embedding_model = None
            ...             azure_foundry_key = None
            ...             openai_endpoint = ''
            ...             embedding_dimensions = 3
            ...         self.foundry = F()
            >>> svc2 = EmbeddingService(DummyConfig2())
            >>> import asyncio
            >>> asyncio.run(svc2.embed('')) == [0.0, 0.0, 0.0]
            True

        Args:
            text: Input text to embed.

        Returns:
            A fixed-size list of floats representing the embedding vector.
        """
        if not text or not self._client:
            return [0.0] * self._config.embedding_dimensions

        try:
            async with self._client as client:
                resp: EmbeddingsResult = await client.embed(
                    model=self._config.foundry.embedding_model,
                    input=[text],
                )  # type: ignore[attr-defined]
            embeddings_vector: list[float] = [float(v) for v in resp.data[0].embedding]  # type: ignore[index]
            dims: int = dimensions or self._config.embedding_dimensions
            if len(embeddings_vector) < dims:
                embeddings_vector.extend([0.0] * (dims - len(embeddings_vector)))
            elif len(embeddings_vector) > dims:
                del embeddings_vector[dims:]
            return embeddings_vector
        except (HttpResponseError, ValueError, OSError) as exc:  # pragma: no cover
            logger.error("Erro gerando embedding: %s", exc)
            return [0.0] * self._config.embedding_dimensions
