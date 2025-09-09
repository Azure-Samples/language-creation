import os
from pydantic_settings import BaseSettings


class LegacyAppConfig(BaseSettings):
    search_service_endpoint: str
    search_service_key: str
    azure_foundry_key: str
    azure_foundry_url: str
    embedding_model: str
    chat_deployment: str
    pdf_index_name: str = "pdf-index"
    pdf_folder: str = ""
    embedding_url: str = ""
    embedding_dimensions: int = 1024
    embedding_endpoint: str = ""
    embedding_vectorizer_deployment: str = ""
    embedding_vectorizer_model: str = ""
    embedding_vectorizer_endpoint: str = ""

    @staticmethod
    def from_env() -> "LegacyAppConfig":
        return LegacyAppConfig(
            search_service_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT", ""),
            search_service_key=os.getenv("AZURE_SEARCH_API_KEY", ""),
            azure_foundry_key=os.getenv("AZURE_FOUNDRY_KEY", ""),
            azure_foundry_url=os.getenv("AZURE_FOUNDRY_URL", ""),
            embedding_model=os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", ""),
            chat_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", ""),
            pdf_index_name=os.getenv("PDF_INDEX_NAME", "pdf-index-v2"),
            pdf_folder=os.getenv("PDF_FOLDER", ""),
            embedding_dimensions=int(os.getenv("EMBED_DIM", "1024")),
            embedding_endpoint=os.getenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", ""),
            embedding_vectorizer_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_VECTORIZER_DEPLOYMENT", ""),
            embedding_vectorizer_model=os.getenv("AZURE_OPENAI_EMBEDDING_VECTORIZER_MODEL", ""),
            embedding_vectorizer_endpoint=os.getenv("AZURE_OPENAI_EMBEDDING_VECTORIZER_ENDPOINT", ""),
        )
import os
from pydantic_settings import BaseSettings


class AppConfig(BaseSettings):
    search_service_endpoint: str
    search_service_key: str
    azure_foundry_key: str
    azure_foundry_url: str
    embedding_model: str
    chat_deployment: str
    pdf_index_name: str = "pdf-index"
    pdf_folder: str = ""
    embedding_url: str = ""
    embedding_dimensions: int = 1024
    embedding_endpoint: str = ""
    embedding_vectorizer_deployment: str = ""
    embedding_vectorizer_model: str = ""
    embedding_vectorizer_endpoint: str = ""

    @staticmethod
    def from_env() -> "AppConfig":
        return AppConfig(
            search_service_endpoint=os.getenv("AZURE_SEARCH_ENDPOINT", ""),
            search_service_key=os.getenv("AZURE_SEARCH_API_KEY", ""),
            azure_foundry_key=os.getenv("AZURE_FOUNDRY_KEY", ""),
            azure_foundry_url=os.getenv("AZURE_FOUNDRY_URL", ""),
            embedding_model=os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", ""),
            chat_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", ""),
            pdf_index_name=os.getenv("PDF_INDEX_NAME", "pdf-index-v2"),
            pdf_folder=os.getenv("PDF_FOLDER", ""),
            embedding_dimensions=int(os.getenv("EMBED_DIM", "1024")),
            embedding_endpoint=os.getenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", ""),
            embedding_vectorizer_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_VECTORIZER_DEPLOYMENT", ""),
            embedding_vectorizer_model=os.getenv("AZURE_OPENAI_EMBEDDING_VECTORIZER_MODEL", ""),
            embedding_vectorizer_endpoint=os.getenv("AZURE_OPENAI_EMBEDDING_VECTORIZER_ENDPOINT", ""),
        )
