"""
Central application settings (initial scaffolding).
"""
from __future__ import annotations
import os

from pydantic_settings import BaseSettings
from pydantic import Field


class AzureSearchSettings(BaseSettings):
    endpoint: str = Field(default_factory=lambda: os.getenv("AZURE_SEARCH_ENDPOINT", ""))
    index_name: str = Field(default_factory=lambda: os.getenv("AZURE_SEARCH_INDEX", os.getenv("PDF_INDEX_NAME", "pdf-index-v2")))


class AzureOpenAISettings(BaseSettings):
    endpoint: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", os.getenv("AZURE_FOUNDRY_URL", "")))
    chat_deployment: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", ""))
    embedding_model: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", ""))


class StorageSettings(BaseSettings):
    account_url: str = Field(default_factory=lambda: os.getenv("AZURE_STORAGE_ACCOUNT_URL", ""))
    source_container: str = Field(default_factory=lambda: os.getenv("AZURE_BLOB_CONTAINER_SOURCE", "pdf-source"))
    artifacts_container: str = Field(default_factory=lambda: os.getenv("AZURE_BLOB_CONTAINER_ARTIFACTS", "artifacts"))


class TranslatorSettings(BaseSettings):
    region: str = Field(default_factory=lambda: os.getenv("AZURE_TRANSLATOR_REGION", ""))
    endpoint: str = Field(default_factory=lambda: os.getenv("AZURE_TRANSLATOR_ENDPOINT", ""))


class AppSettings(BaseSettings):
    search: AzureSearchSettings = Field(default_factory=AzureSearchSettings)
    openai: AzureOpenAISettings = Field(default_factory=AzureOpenAISettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    translator: TranslatorSettings = Field(default_factory=TranslatorSettings)

    class Config:
        env_prefix = ""  # explicit field env names


def load_settings() -> AppSettings:
    return AppSettings()

# --- Legacy compatibility (migrated from deleted modules) ---
class FoundryAuthConfig(BaseSettings):
    api_key: str = Field(default_factory=lambda: os.getenv("AZURE_FOUNDRY_KEY", ""))


class ChatConfig(BaseSettings):
    endpoint: str = Field(default_factory=lambda: os.getenv("AZURE_FOUNDRY_URL", ""))
    deployment: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", ""))
    auth: FoundryAuthConfig = Field(default_factory=FoundryAuthConfig)


class EmbeddingConfig(BaseSettings):
    endpoint: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", ""))
    model: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", ""))
    dimensions: int = Field(default_factory=lambda: int(os.getenv("EMBED_DIM", "1024")))
    auth: FoundryAuthConfig = Field(default_factory=FoundryAuthConfig)


class EmbeddingVectorizerConfig(BaseSettings):
    endpoint: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_VECTORIZER_ENDPOINT", ""))
    model: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_VECTORIZER_MODEL", ""))
    deployment: str = Field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_VECTORIZER_DEPLOYMENT", ""))


class SearchConfigLegacy(BaseSettings):
    endpoint: str = Field(default_factory=lambda: os.getenv("AZURE_SEARCH_ENDPOINT", ""))
    key: str = Field(default_factory=lambda: os.getenv("AZURE_SEARCH_API_KEY", ""))
    index_name: str = Field(default_factory=lambda: os.getenv("PDF_INDEX_NAME", "pdf-index-v2"))


class PDFIngestionConfig(BaseSettings):
    folder: str = Field(default_factory=lambda: os.getenv("PDF_FOLDER", ""))


class AppConfigBundle(BaseSettings):
    search: SearchConfigLegacy = Field(default_factory=SearchConfigLegacy)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    embedding_vectorizer: EmbeddingVectorizerConfig = Field(default_factory=EmbeddingVectorizerConfig)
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
    def search_service_endpoint(self) -> str: return self._b.search.endpoint
    @property
    def search_service_key(self) -> str: return self._b.search.key
    @property
    def pdf_index_name(self) -> str: return self._b.search.index_name
    @property
    def pdf_folder(self) -> str: return self._b.pdf.folder
    @property
    def azure_foundry_key(self) -> str: return self._b.auth.api_key
    @property
    def azure_foundry_url(self) -> str: return self._b.chat.endpoint
    @property
    def chat_deployment(self) -> str: return self._b.chat.deployment
    @property
    def embedding_endpoint(self) -> str: return self._b.embedding.endpoint
    @property
    def embedding_model(self) -> str: return self._b.embedding.model
    @property
    def embedding_dimensions(self) -> int: return self._b.embedding.dimensions
    @property
    def embedding_vectorizer_endpoint(self) -> str: return self._b.embedding_vectorizer.endpoint
    @property
    def embedding_vectorizer_model(self) -> str: return self._b.embedding_vectorizer.model
    @property
    def embedding_vectorizer_deployment(self) -> str: return self._b.embedding_vectorizer.deployment


def load_app_config(compat: bool = True):
    bundle = AppConfigBundle.load()
    return (bundle, AppConfigAdapter(bundle)) if compat else bundle

