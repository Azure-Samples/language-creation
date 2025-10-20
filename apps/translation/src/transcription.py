"""Utilities to load and execute an MLflow transcription model."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, cast

import joblib
import mlflow.pyfunc
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import DefaultAzureCredential

from src import logger


@dataclass(frozen=True)
class AMLModelLocator:
	"""Points to a registered Azure ML model."""

	subscription_id: str
	resource_group: str
	workspace_name: str
	model_name: str
	model_version: str | None = None

	@classmethod
	def from_env(cls) -> "AMLModelLocator":
		subscription_id = os.getenv("AZURE_SUBSCRIPTION_ID")
		resource_group = os.getenv("AZURE_RESOURCE_GROUP")
		workspace_name = os.getenv("AZUREML_WORKSPACE_NAME")
		model_name = os.getenv("AZUREML_TRANSCRIPTION_MODEL_NAME")
		model_version = os.getenv("AZUREML_TRANSCRIPTION_MODEL_VERSION")
		missing = [
			key
			for key, value in {
				"AZURE_SUBSCRIPTION_ID": subscription_id,
				"AZURE_RESOURCE_GROUP": resource_group,
				"AZUREML_WORKSPACE_NAME": workspace_name,
				"AZUREML_TRANSCRIPTION_MODEL_NAME": model_name,
			}.items()
			if not value
		]
		if missing:
			raise ValueError(
				"Missing Azure ML settings: " + ", ".join(missing)
			)
		return cls(
			subscription_id=cast(str, subscription_id),
			resource_group=cast(str, resource_group),
			workspace_name=cast(str, workspace_name),
			model_name=cast(str, model_name),
			model_version=model_version,
		)


@dataclass(frozen=True)
class TranscriptionResult:
	"""The text extracted from an audio input."""

	text: str
	model_path: Path


class MLFlowTranscriptionService:
	"""Loads an MLflow model from Azure ML and runs offline inference."""

	def __init__(self, locator: AMLModelLocator) -> None:
		self._locator = locator
		self._credential = DefaultAzureCredential()
		self._model_lock = Lock()
		self._model: mlflow.pyfunc.PyFuncModel | Any | None = None
		self._model_dir = Path(tempfile.mkdtemp(prefix="transcription-model-"))

	def ensure_ready(self) -> None:
		"""Materialise the model on disk when the API starts."""

		if self._model is None:
			self._load_model()

	def transcribe(self, audio_bytes: bytes, content_type: str | None = None) -> TranscriptionResult:
		if not audio_bytes:
			raise ValueError("Audio stream is empty.")
		model = self._load_model()
		payload: dict[str, Any] = {
			"audio": audio_bytes,
			"content_type": content_type or "audio/wav",
		}
		logger.debug("Running transcription model located at %s", self._model_dir)
		# We cannot predict the exact interface of the MLflow model, so we try
		# sensible calling conventions commonly used for speech models.
		try:
			prediction = model.predict([payload])  # type: ignore[call-arg]
		except AttributeError:
			prediction = model(payload)  # type: ignore[operator]

		if isinstance(prediction, (list, tuple)) and prediction:
			text = str(prediction[0])
		else:
			text = str(prediction)
		return TranscriptionResult(text=text, model_path=self._model_dir)

	def _load_model(self) -> mlflow.pyfunc.PyFuncModel | Any:
		with self._model_lock:
			if self._model is not None:
				return self._model

			logger.info(
				"Downloading MLflow model '%s' from Azure ML workspace '%s/%s'",
				self._locator.model_name,
				self._locator.resource_group,
				self._locator.workspace_name,
			)
			model_path = self._download_model()
			try:
				# MLflow models expose a 'model' directory when exported.
				candidate = model_path / "model"
				if candidate.exists():
					self._model = mlflow.pyfunc.load_model(candidate)
				else:
					self._model = joblib.load(model_path / "model.pkl")
			except (OSError, FileNotFoundError) as exc:
				logger.exception("Failed to load MLflow transcription model")
				raise RuntimeError("Unable to load the MLflow transcription model.") from exc

			return self._model

	def _download_model(self) -> Path:
		try:
			# Import lazily so unit tests can mock the Azure ML client without
			# pulling heavy dependencies when not needed.
			from azure.ai.ml import MLClient

			client = MLClient(
				credential=self._credential,
				subscription_id=self._locator.subscription_id,
				resource_group_name=self._locator.resource_group,
				workspace_name=self._locator.workspace_name,
			)
			download_path = client.models.download(
				name=self._locator.model_name,
				version=self._locator.model_version,
				download_path=str(self._model_dir),
			)
			return Path(download_path)
		except ResourceNotFoundError as exc:
			logger.exception("Registered Azure ML model not found")
			raise RuntimeError("Registered Azure ML model not found.") from exc


__all__ = [
	"AMLModelLocator",
	"MLFlowTranscriptionService",
	"TranscriptionResult",
]

