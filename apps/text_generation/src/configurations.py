from __future__ import annotations

import os

from pydantic import Field
from pydantic_settings import BaseSettings


class FoundryAuthConfig(BaseSettings):
    api_key: str = Field(default_factory=lambda: os.getenv("AZURE_FOUNDRY_KEY", ""))


class ChatConfig(BaseSettings):
    endpoint: str = Field(default_factory=lambda: os.getenv("AZURE_FOUNDRY_URL", ""))
    deployment: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "")
    )
    auth: FoundryAuthConfig = Field(default_factory=FoundryAuthConfig)


class EmbeddingConfig(BaseSettings):
    endpoint: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", "")
    )
    model: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", "")
    )
    dimensions: int = Field(default_factory=lambda: int(os.getenv("EMBED_DIM", "1024")))
    auth: FoundryAuthConfig = Field(default_factory=FoundryAuthConfig)


class EmbeddingVectorizerConfig(BaseSettings):
    endpoint: str = Field(
        default_factory=lambda: os.getenv(
            "AZURE_OPENAI_EMBEDDING_VECTORIZER_ENDPOINT", ""
        )
    )
    model: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_VECTORIZER_MODEL", "")
    )
    deployment: str = Field(
        default_factory=lambda: os.getenv(
            "AZURE_OPENAI_EMBEDDING_VECTORIZER_DEPLOYMENT", ""
        )
    )


class SearchConfig(BaseSettings):
    endpoint: str = Field(
        default_factory=lambda: os.getenv("AZURE_SEARCH_ENDPOINT", "")
    )
    key: str = Field(default_factory=lambda: os.getenv("AZURE_SEARCH_API_KEY", ""))
    index_name: str = Field(
        default_factory=lambda: os.getenv("PDF_INDEX_NAME", "pdf-index-v2")
    )


class PDFIngestionConfig(BaseSettings):
    folder: str = Field(default_factory=lambda: os.getenv("PDF_FOLDER", ""))


class AppConfigBundle(BaseSettings):
    search: SearchConfig = Field(default_factory=SearchConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    embedding_vectorizer: EmbeddingVectorizerConfig = Field(
        default_factory=EmbeddingVectorizerConfig
    )
    chat: ChatConfig = Field(default_factory=ChatConfig)
    pdf: PDFIngestionConfig = Field(default_factory=PDFIngestionConfig)
    auth: FoundryAuthConfig = Field(default_factory=FoundryAuthConfig)

    @classmethod
    def load(cls) -> "AppConfigBundle":
        return cls()


class AppConfigAdapter:
    def __init__(self, bundle: AppConfigBundle):
        self._b = bundle

    @property
    def search_service_endpoint(self) -> str:
        return self._b.search.endpoint

    @property
    def search_service_key(self) -> str:
        return self._b.search.key

    @property
    def pdf_index_name(self) -> str:
        return self._b.search.index_name

    @property
    def pdf_folder(self) -> str:
        return self._b.pdf.folder

    @property
    def azure_foundry_key(self) -> str:
        return self._b.auth.api_key

    @property
    def azure_foundry_url(self) -> str:
        return self._b.chat.endpoint

    @property
    def chat_deployment(self) -> str:
        return self._b.chat.deployment

    @property
    def embedding_endpoint(self) -> str:
        return self._b.embedding.endpoint

    @property
    def embedding_model(self) -> str:
        return self._b.embedding.model

    @property
    def embedding_dimensions(self) -> int:
        return self._b.embedding.dimensions

    @property
    def embedding_vectorizer_endpoint(self) -> str:
        return self._b.embedding_vectorizer.endpoint

    @property
    def embedding_vectorizer_model(self) -> str:
        return self._b.embedding_vectorizer.model


def load_app_config(compat: bool = True):
    bundle = AppConfigBundle.load()
    return (bundle, AppConfigAdapter(bundle)) if compat else bundle
