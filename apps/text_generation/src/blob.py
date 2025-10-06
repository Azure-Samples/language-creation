from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Optional, Tuple, Any, BinaryIO
import os
import tempfile
import shutil
import pathlib

try:  # pragma: no cover - allow module import without FastAPI during tests
	from fastapi import UploadFile
except ImportError:  # pragma: no cover - minimal stub for type checking
	from typing import Any

	class UploadFile:  # type: ignore[misc]
		def __init__(self, filename: str = "", file: BinaryIO | None = None) -> None:
			self.filename = filename
			self.file = file

try:  # pragma: no cover - optional for unit tests
	from azure.identity import DefaultAzureCredential  # type: ignore[import-not-found]
	from azure.storage.blob import BlobServiceClient  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - provide sentinels when azure packages missing
	DefaultAzureCredential = None  # type: ignore[assignment]
	BlobServiceClient = None  # type: ignore[assignment]

from config.settings import BlobConfig


LANGUAGES = ["matis", "mayuruna", "katukina"]
TYPES = ["paper", "book", "dictionary"]


class BlobUploaderPrototype(ABC):
	"""Prototype interface for blob uploaders."""

	@abstractmethod
	def clone(self) -> Any:
		"""Create a copy of this uploader instance."""

	@abstractmethod
	def upload_pdf(self, file_path: str) -> str:
		"""Upload a PDF and return the blob path.

		Args:
			file_path: Local path to the PDF file.

		Returns:
			The path of the uploaded blob inside the container.
		"""


class BlobStorageUploader(BlobUploaderPrototype):
	"""Uploader that sends PDF files to Azure Blob Storage organized by language and type.

	The class implements the Prototype pattern via `clone()` so different uploader
	instances can be created from a base configuration. For easier testing, a
	container client may be injected directly.

	Args:
		config: `BlobConfig` containing connection details.
		container_client: Optional pre-created container client for testing or
			advanced scenarios. If None, the client is created from the
			connection string in `config`.
	"""

	def __init__(self, config: BlobConfig, container_client: Optional[Any] = None):
		self.config = config
		if container_client is not None:
			# Allow dependency injection for testing
			self.container_client = container_client
			self.client = None
		else:
			if BlobServiceClient is None or DefaultAzureCredential is None:
				raise RuntimeError("Azure Blob dependencies are required when no container client is provided")
			credential = DefaultAzureCredential()
			self.client = BlobServiceClient(account_url=self.config.account_url, credential=credential)
			self.container_client = self.client.get_container_client(self.config.container_name)

	def clone(self) -> "BlobStorageUploader":
		"""Return a deep copy of this uploader (including config).

		Note: cloned uploader will keep the same container client reference.
		"""

		return deepcopy(self)

	def infer_language_and_type(self, filename: str) -> Tuple[str, str]:
		"""Infer language and document type from a filename.

		Simple heuristic: find the first known language and type contained in the
		lowercased filename. Falls back to 'unknown' and 'other'.

		Args:
			filename: Name of the file to inspect.

		Returns:
			A tuple (language, doc_type).
		"""

		lower = filename.lower()
		language = next((lang for lang in LANGUAGES if lang in lower), "unknown")
		doc_type = next((typ for typ in TYPES if typ in lower), "other")
		return language, doc_type

	def upload_pdf(self, file_path: str) -> str:
		"""Upload a PDF file to the container under language/type folders.

		The blob path will be: <language>/<type>/<filename>

		Args:
			file_path: Local path to the PDF file.

		Returns:
			The blob path used for the uploaded file.
		"""

		filename = os.path.basename(file_path)
		language, doc_type = self.infer_language_and_type(filename)
		blob_path = f"{language}/{doc_type}/{filename}"
		# Open the file in binary mode and upload. The container client is
		# expected to implement upload_blob(blob_path, data, overwrite=True).
		with open(file_path, "rb") as data:
			self.container_client.upload_blob(blob_path, data, overwrite=True)
		return blob_path


def make_blob_uploader() -> BlobStorageUploader:
    """Create a BlobStorageUploader using environment-backed Pydantic settings.

    Assumes `BlobConfig` accepts `connection_string` and `container_name`.
    """
    cfg = BlobConfig()
    return BlobStorageUploader(cfg)


def save_upload_to_temp(upload: UploadFile) -> str:
    """Save an UploadFile to a temporary file and return the file path."""
    if not upload.filename:
        raise ValueError("UploadFile must have a filename")
    suffix = pathlib.Path(upload.filename).suffix or ""
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as out_file:
        if upload.file is None:
            raise ValueError("UploadFile must provide a file handle")
        shutil.copyfileobj(upload.file, out_file)
    return tmp_path
