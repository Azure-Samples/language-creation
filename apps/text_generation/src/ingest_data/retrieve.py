"""
This module provides NL-to-SQL and NL-to-NoSQL conversion capabilities for multi-modal applications.
It now also supports searching indexed data in Azure AI Search and performing search queries against
an Azure Cosmos DB container.

Classes:
    NLToSQL:
        Translates natural language queries into SQL query templates for Postgres.
    NLToNoSQL:
        Translates natural language queries into NoSQL query templates for document stores (Azure Cosmos DB)
        and key-value stores (Redis).
    AzureAISearchTool:
        Executes search queries against an Azure AI Search index.
    CosmosSearchTool:
        Executes search operations against an Azure Cosmos DB container.

Usage:
    Instantiate the desired class and call its search or convert methods as needed.

Doctest examples:

>>> # AzureAISearchTool requires valid configuration; when missing it raises ValueError
>>> try:
...     AzureAISearchTool('', '', '')
... except ValueError:
...     print('missing')
missing

>>> # PDFLoader.listdir and load_pdfs behave predictably for missing files
>>> import tempfile, os
>>> d = tempfile.mkdtemp()
>>> open(os.path.join(d, 'doc.pdf'), 'wb').close()
>>> open(os.path.join(d, 'readme.txt'), 'w').close()
>>> pl = PDFLoader()
>>> pl.list_pdfs(d) == [os.path.join(d, 'doc.pdf')]
True
>>> pl.load_pdfs('nonexistent.pdf') == ''
True
"""

import glob
import logging
import os
from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.cosmos.aio import CosmosClient
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import SearchIndex
from pypdf import PdfReader
from semantic_kernel.functions.kernel_function_decorator import kernel_function

logger = logging.getLogger(__name__)


class AzureAISearchTool:
    """
    Uses Azure AI Search to perform search queries on indexed data.
    """

    def __init__(self, endpoint: str, index_name: str, key: str):
        """
        Initialize the AzureAISearchTool.

        Args:
            endpoint (str, optional): Azure AI Search service endpoint. Defaults to os.environ["AZURE_AI_SEARCH_SERVICE"].
            index_name (str, optional): Name of the search index. Defaults to os.environ["AZURE_AI_INDEX"].
            key (str, optional): Azure AI Search API key. Defaults to os.environ["AZURE_AI_SEARCH_KEY"].

        Doctest (constructor failure):

        >>> try:
        ...     AzureAISearchTool('', '', '')
        ... except ValueError:
        ...     print('missing')
        missing
        """
        self.endpoint = endpoint or os.environ.get("AZURE_AI_SEARCH_SERVICE", "")
        self.index_name = index_name or os.environ.get("AZURE_AI_INDEX", "")
        self.key = key or os.environ.get("AZURE_AI_SEARCH_KEY", "")
        if not (self.endpoint and self.index_name and self.key):
            logger.error("Azure AI Search configuration missing.")
            raise ValueError("Azure AI Search configuration required.")
        self.search_client = SearchClient(
            endpoint=self.endpoint,
            index_name=self.index_name,
            credential=AzureKeyCredential(self.key),
        )

    @kernel_function(
        name="search_index",
        description="Executa uma busca no índice Azure AI Search e retorna documentos relevantes",
    )
    def search(self, query: str) -> list[dict[str, Any]]:
        """
        Execute a search query against the Azure AI Search index.

        Args:
            query (str): The search text query.

        Returns:
            List[Dict[str, Any]]: A list of search result documents.
        """
        try:
            results = self.search_client.search(search_text=query, top=10)
            output = []
            for result in results:
                try:
                    output.append(
                        {
                            "chunk_id": result.get("chunk_id", None),
                            "chunk_topic": result.get("chunk_topic", None),
                            "chunk_summary": result.get("chunk_summary", None),
                            "chunk_content": result.get("chunk_content", None),
                        }
                    )
                except Exception:  # pragma: no cover
                    continue
            return output
        except Exception as e:
            logger.error("Error performing Azure AI Search: %s", str(e))
            return []

    def create_index(self, index_schema: SearchIndex) -> dict:
        """
        Create a new index in the Azure AI Search service using the provided index schema.

        Args:
            index_schema (SearchIndex): A SearchIndex object defining the schema of the new index.

        Returns:
            dict: A dictionary containing the result of the index creation operation.
                  On success, returns the created index name; on failure, returns an error message.
        """
        try:
            index_client = SearchIndexClient(
                endpoint=self.endpoint, credential=AzureKeyCredential(self.key)
            )
            created_index = index_client.create_index(index_schema)
            return {"status": "Index created", "index": created_index.name}
        except Exception as e:
            logger.error("Error creating Azure AI Search index: %s", str(e))
            return {"error": str(e)}


class CosmosSearchTool:
    """
    Performs search operations on an Azure Cosmos DB container.
    """

    def __init__(
        self, endpoint: str, key: str, database_name: str, container_name: str
    ):
        """
        Initialize the CosmosSearchTool.

        Args:
            endpoint (str, optional): Azure Cosmos DB endpoint. Defaults to os.environ["COSMOS_ENDPOINT"].
            key (str, optional): Azure Cosmos DB key. Defaults to os.environ["COSMOS_KEY"].
            database_name (str, optional): The database name in Cosmos DB. Defaults to os.environ["COSMOS_DATABASE"].
            container_name (str, optional): The container (collection) name. Defaults to os.environ["COSMOS_CONTAINER"].
        """
        self.endpoint = endpoint or os.environ.get("COSMOS_ENDPOINT", "")
        self.key = key or os.environ.get("COSMOS_KEY", "")
        self.database_name = database_name or os.environ.get("COSMOS_DATABASE", "")
        self.container_name = container_name or os.environ.get("COSMOS_CONTAINER", "")
        if not (
            self.endpoint and self.key and self.database_name and self.container_name
        ):
            logger.error("Azure Cosmos DB configuration missing.")
            raise ValueError("Azure Cosmos DB configuration required.")

    async def search(self, query: str) -> list[dict[str, Any]]:
        """
        Execute a search query against the Cosmos DB container using SQL query language.

        Args:
            query (str): A filter condition to be used in the WHERE clause.

        Returns:
            List[Dict[str, Any]]: A list of documents that match the query.
        """
        try:
            client = CosmosClient(self.endpoint, credential=self.key)
            async with client:
                database = client.get_database_client(self.database_name)
                container = database.get_container_client(self.container_name)
                # Build a SQL query with the provided condition.
                sql_query = f"SELECT * FROM c WHERE {query}"
                items = [
                    item
                    async for item in container.query_items(
                        query=sql_query, enable_cross_partition_query=True
                    )
                ]
                return items
        except Exception as e:
            logger.error("Error performing Cosmos DB search: %s", str(e))
            return []


class PDFLoader:
    """
    Loads PDF files and extracts text content using pypdf.

    The helper methods are intentionally small and easy to test; the doctests in
    the module-level docstring demonstrate basic behaviors such as listing PDF
    files and handling missing files when loading content.
    """

    @kernel_function(
        name="list_pdf_files",
        description="Lists all PDF files in the specified directory.",
    )
    def list_pdfs(self, folder: str) -> list[str]:
        """
        Lists all PDF files in a given directory.

        Args:
            folder (str): Path to the directory.

        Returns:
            List[str]: A list of file paths for PDF files found in the directory.
        """
        try:
            pdf_files = glob.glob(os.path.join(folder, "*.pdf"))
            return pdf_files
        except Exception as e:
            logger.error("Error listing PDF files in %s: %s", folder, str(e))
            return []

    @kernel_function(
        name="load_pdf_files",
        description="Loads a PDF file and extracts text from a range of pages with optional offset.",
    )
    def load_pdfs(self, file_path: str, page_amount: int = 10, offset: int = 0) -> str:
        """
        Extracts text from a range of pages in a PDF file, starting from offset.

        Args:
            file_path (str): Path to the PDF file.
            page_amount (int, optional): Number of pages to extract text from. Defaults to 10.
            offset (int, optional): Page offset to start extraction. Defaults to 0 (first page).

        Returns:
            str: The extracted text content from the PDF file.
        """
        try:
            with open(file_path, "rb") as f:
                reader = PdfReader(f)
                content = ""
                start = offset
                end = offset + page_amount
                for page in reader.pages[start:end]:
                    content += page.extract_text() or ""
        except Exception as e:
            logger.error("Error reading PDF file %s: %s", file_path, str(e))
            content = ""
        return content
