import os
import sys
import tempfile
from unittest.mock import patch
import pytest

# Ensure pytest can import the package module from the source folder
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from blob import BlobConfig, BlobStorageUploader

class DummyContainerClient:
    """Simple in-memory container client for tests.

    Attributes:
        uploaded: dict mapping blob path to bytes uploaded.
    """

    def __init__(self):
        self.uploaded = {}

    def upload_blob(self, blob_path, data, overwrite):
        """Simulate upload by storing the file bytes in a dict."""

        self.uploaded[blob_path] = data.read()
        return True

class DummyBlobServiceClient:
    def __init__(self, *args, **kwargs):
        self.dummy_container = DummyContainerClient()

    def get_container_client(self, container_name):
        return self.dummy_container

def test_blob_storage_uploader_upload_pdf():
    """Integration-style unit test using a dummy container client.

    The uploader is constructed with an injected dummy container client so no
    live Azure calls occur.
    """

    dummy_container = DummyContainerClient()
    config = BlobConfig(connection_string="dummy", container_name="test-container")
    uploader = BlobStorageUploader(config, container_client=dummy_container)

    # Create a dummy PDF file
    with tempfile.NamedTemporaryFile(suffix="_matis_paper.pdf", delete=False) as tmp:
        tmp.write(b"PDFDATA")
        tmp_path = tmp.name

    try:
        blob_path = uploader.upload_pdf(tmp_path)
        assert blob_path.startswith("matis/paper/")
        # Check that the file was uploaded to the correct path
        assert dummy_container.uploaded[blob_path] == b"PDFDATA"
    finally:
        os.remove(tmp_path)

def test_infer_language_and_type():
    config = BlobConfig(connection_string="dummy", container_name="test-container")
    uploader = BlobStorageUploader(config, container_client=DummyContainerClient())
    assert uploader.infer_language_and_type("katukina_book.pdf") == ("katukina", "book")
    assert uploader.infer_language_and_type("mayuruna_dictionary.pdf") == ("mayuruna", "dictionary")
    assert uploader.infer_language_and_type("unknownfile.pdf") == ("unknown", "other")
