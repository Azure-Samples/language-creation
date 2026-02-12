"""
Central application settings (initial scaffolding).

This module contains pydantic-based settings classes used throughout the
text-generation app. Doctest examples are included to verify environment-driven
behavior in a deterministic way (they explicitly set/pop environment variables).

Examples
--------
>>> import os
>>> # Ensure index-related env vars are not set for deterministic test
>>> os.environ.pop("AZURE_SEARCH_INDEX", None)
>>> os.environ.pop("PDF_INDEX_NAME", None)
>>> from config.settings import AzureSearchSettings
>>> AzureSearchSettings().index_name
'pdf-index-v2'
>>> os.environ['AZURE_SEARCH_INDEX'] = 'my-index'
>>> AzureSearchSettings().index_name
'my-index'
>>> os.environ.pop('AZURE_SEARCH_INDEX', None)
"""

from __future__ import annotations

import os

from pydantic import Field
from pydantic_settings import BaseSettings


class AzureSearchSettings(BaseSettings):
    """Configuration for Azure Search / Cognitive Search integration.

    Attributes
    ----------
    endpoint:
        The Azure Cognitive Search service endpoint, typically of the form
        "https://<service-name>.search.windows.net". Falls back to an empty
        string if the environment variable is not set.
    index_name:
        The name of the search index to target. Resolution order:
        1. AZURE_SEARCH_INDEX
        2. PDF_INDEX_NAME
        3. Defaults to "pdf-index-v2"

    Doctests
    --------
    The examples below manipulate os.environ explicitly so doctests stay
    deterministic when run in different environments:

    >>> import os
    >>> os.environ.pop("AZURE_SEARCH_INDEX", None)
    >>> os.environ.pop("PDF_INDEX_NAME", None)
    >>> AzureSearchSettings().index_name
    'pdf-index-v2'
    >>> os.environ['AZURE_SEARCH_INDEX'] = 'search-index-123'
    >>> AzureSearchSettings().index_name
    'search-index-123'
    >>> os.environ.pop('AZURE_SEARCH_INDEX', None)
    """

    endpoint: str = Field(
        default_factory=lambda: os.getenv("AZURE_AI_SEARCH_ENDPOINT", "")
    )
    index_name: str = Field(
        default_factory=lambda: os.getenv(
            "AZURE_SEARCH_INDEX", os.getenv("PDF_INDEX_NAME", "pdf-index-v2")
        )
    )
    azure_search_key: str = Field(
        default_factory=lambda: os.getenv("AZURE_AI_SEARCH_KEY", "")
    )
    embedding_vectorizer_endpoint: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", "")
    )
    embedding_vectorizer_model: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", "")
    )


class AzureFoundrySettings(BaseSettings):
    """Configuration for the Foundry / OpenAI-like endpoint.

    Attributes
    ----------
    openai_endpoint:
        Endpoint used for OpenAI-compatible API calls (e.g. Azure OpenAI).
        Falls back to AZURE_FOUNDRY_URL when AZURE_OPENAI_ENDPOINT is not set.
    foundry_endpoint:
        URL for the Foundry service.
    services_endpoint:
        Generic services endpoint (used by some deployments).
    chat_model:
        Default chat model name used for chat completions.
    embedding_model:
        Default model name used to generate embeddings.

    Doctests
    --------
    >>> import os
    >>> os.environ.pop("AZURE_OPENAI_ENDPOINT", None)
    >>> os.environ.pop("AZURE_FOUNDRY_URL", None)
    >>> from config.settings import AzureFoundrySettings
    >>> AzureFoundrySettings().openai_endpoint
    ''
    >>> os.environ['AZURE_FOUNDRY_URL'] = 'https://foundry.example'
    >>> AzureFoundrySettings().openai_endpoint
    'https://foundry.example'
    >>> os.environ.pop('AZURE_FOUNDRY_URL', None)
    """

    openai_endpoint: str = Field(
        default_factory=lambda: os.getenv(
            "AZURE_OPENAI_ENDPOINT", os.getenv("AZURE_FOUNDRY_URL", "")
        )
    )
    foundry_endpoint: str = Field(
        default_factory=lambda: os.getenv("AZURE_FOUNDRY_URL", "")
    )
    services_endpoint: str = Field(
        default_factory=lambda: os.getenv("AZURE_SERVICES_ENDPOINT", "")
    )
    chat_model: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_CHAT_MODEL", "")
    )
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", "")
    )


class BlobConfig(BaseSettings):
    """Configuration for Azure Blob Storage usage.

    Attributes
    ----------
    account_url:
        Account URL for the storage account (e.g. "https://<account>.blob.core.windows.net").
    container_name:
        Source container name (default "pdf-source").
    artifacts_container:
        Container used for artifacts (default "artifacts").

    Doctests
    --------
    >>> import os
    >>> os.environ.pop("AZURE_BLOB_CONTAINER_SOURCE", None)
    >>> os.environ.pop("AZURE_BLOB_CONTAINER_ARTIFACTS", None)
    >>> from config.settings import BlobConfig
    >>> BlobConfig().container_name
    'pdf-source'
    >>> os.environ['AZURE_BLOB_CONTAINER_SOURCE'] = 'custom-source'
    >>> BlobConfig().container_name
    'custom-source'
    >>> os.environ.pop('AZURE_BLOB_CONTAINER_SOURCE', None)
    """

    account_url: str = Field(
        default_factory=lambda: os.getenv("AZURE_STORAGE_ACCOUNT_URL", "")
    )
    container_name: str = Field(
        default_factory=lambda: os.getenv("AZURE_BLOB_CONTAINER_SOURCE", "pdf-source")
    )
    artifacts_container: str = Field(
        default_factory=lambda: os.getenv("AZURE_BLOB_CONTAINER_ARTIFACTS", "artifacts")
    )


class CosmosSettings(BaseSettings):
    """Configuration for Azure Cosmos DB persistence."""

    endpoint: str = Field(default_factory=lambda: os.getenv("COSMOS_DB_ENDPOINT", ""))
    database_name: str = Field(
        default_factory=lambda: os.getenv("COSMOS_DATABASE_ORIGINAL", "")
    )
    container_name: str = Field(
        default_factory=lambda: os.getenv("COSMOS_CONTAINER", "")
    )
    key: str = Field(default_factory=lambda: os.getenv("COSMOS_DB_KEY", ""))
    partition_key: str = Field(
        default_factory=lambda: os.getenv("COSMOS_PARTITION_KEY", "")
    )


class AppSettings(BaseSettings):
    """Aggregate application settings.

    Attributes
    ----------
    search:
        Instance of [`AzureSearchSettings`](apps/text_generation/src/config/settings.py).
    foundry:
        Instance of [`AzureFoundrySettings`](apps/text_generation/src/config/settings.py).
    storage:
        Instance of [`BlobConfig`](apps/text_generation/src/config/settings.py).

    Notes
    -----
    The nested settings are constructed by default_factory to ensure each
    namespace is validated independently by pydantic.

    Doctests
    --------
    >>> import os
    >>> os.environ.pop("AZURE_SEARCH_INDEX", None)
    >>> from config.settings import AppSettings
    >>> s = AppSettings()
    >>> hasattr(s, 'search') and hasattr(s, 'foundry') and hasattr(s, 'storage')
    True
    """

    search: AzureSearchSettings = Field(default_factory=AzureSearchSettings)
    foundry: AzureFoundrySettings = Field(default_factory=AzureFoundrySettings)
    storage: BlobConfig = Field(default_factory=BlobConfig)
    cosmos: CosmosSettings = Field(default_factory=CosmosSettings)
    embedding_dimensions: int = Field(
        default_factory=lambda: int(
            os.getenv("AZURE_OPENAI_EMBEDDING_DIMENSIONS", 1536)
        )
    )
    azure_foundry_key: str = Field(
        default_factory=lambda: os.getenv("AZURE_FOUNDRY_KEY", "")
    )

    class Config:
        env_prefix = ""  # explicit field env names


def load_settings() -> AppSettings:
    """Create and return the application settings.

    This helper constructs an `AppSettings` instance, which in turn reads
    environment variables and applies defaults. Prefer calling this helper
    at application startup for clarity and for potential future hooks.

    Doctest
    -------
    >>> import os
    >>> os.environ.pop("AZURE_OPENAI_CHAT_MODEL", None)
    >>> from config.settings import load_settings, AppSettings
    >>> isinstance(load_settings(), AppSettings)
    True
    """
    return AppSettings()
