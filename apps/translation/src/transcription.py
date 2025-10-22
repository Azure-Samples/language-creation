"""Utilities to load and execute an MLflow transcription model."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, cast

import mlflow
import mlflow.pyfunc
from mlflow.pyfunc import PyFuncModel

from src import logger

try:  # pragma: no cover - optional transformers extra
	from mlflow import transformers as mlflow_transformers
except ImportError:  # pragma: no cover - transformers extra not installed
	mlflow_transformers = None  # type: ignore[assignment]


DEFAULT_TRACKING_URI = (
	"azureml://eastus2.api.azureml.ms/mlflow/v1.0/subscriptions/"
	f"{os.getenv('AZURE_WHISPER_SUBSCRIPTION_ID')}/resourceGroups/{os.getenv('AZURE_WHISPER_RESOURCE_GROUP')}/"
	"providers/Microsoft.MachineLearningServices/workspaces/ml-sandbox-core"
)

DEFAULT_MODEL_URI = "models:/whisper-Mayoruna-v3/1"

DEFAULT_GENERATE_KWARGS: dict[str, Any] = {
	"repetition_penalty": 1.2,
	"no_repeat_ngram_size": 3,
	"max_new_tokens": 128,
	"do_sample": False,
}

_CONTENT_TYPE_SUFFIX: dict[str, str] = {
	"audio/wav": ".wav",
	"audio/x-wav": ".wav",
	"audio/mpeg": ".mp3",
	"audio/ogg": ".ogg",
	"audio/webm": ".webm",
	"audio/opus": ".opus",
}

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
	"""Loads an MLflow model and exposes a unified transcription interface."""

	def __init__(self, locator: AMLModelLocator) -> None:
		self._locator = locator
		self._model_lock = Lock()
		self._pipeline: Any | None = None
		self._pyfunc_model: PyFuncModel | Any | None = None
		self._model_uri = (
			os.getenv("MLFLOW_TRANSCRIPTION_MODEL_URI")
			or os.getenv("MODEL_URI")
			or os.getenv("model_uri")
			or DEFAULT_MODEL_URI
		)
		self._tracking_uri = (
			os.getenv("MLFLOW_TRACKING_URI")
			or os.getenv("tracking_uri")
			or DEFAULT_TRACKING_URI
		)
		self._generate_kwargs = self._load_generate_kwargs()
		if self._tracking_uri:
			mlflow.set_tracking_uri(self._tracking_uri)
		logger.debug(
			"MLflow transcription configured with tracking URI '%s' and model URI '%s'",
			self._tracking_uri,
			self._model_uri,
		)

	def ensure_ready(self) -> None:
		"""Initialise models ahead of the first request."""

		self._ensure_models_loaded()

	def transcribe(self, audio_bytes: bytes, content_type: str | None = None) -> TranscriptionResult:
		if not audio_bytes:
			raise ValueError("Audio stream is empty.")

		self._ensure_models_loaded()
		audio_path = self._write_audio_to_disk(audio_bytes, content_type)
		try:
			if self._pipeline is not None:
				logger.debug("Running transformers pipeline for transcription")
				text = self._run_pipeline(audio_path)
			elif self._pyfunc_model is not None:
				logger.debug("Running MLflow pyfunc model for transcription")
				text = self._run_pyfunc(audio_path)
			else:  # pragma: no cover - defensive guard
				raise RuntimeError("No MLflow model available for transcription.")
		finally:
			with suppress(FileNotFoundError):
				audio_path.unlink()

		return TranscriptionResult(text=text, model_path=Path(self._model_uri))

	def _ensure_models_loaded(self) -> None:
		with self._model_lock:
			if self._pipeline is not None or self._pyfunc_model is not None:
				return
			self._pipeline = self._try_load_pipeline(self._model_uri)
			if self._pipeline is None:
				self._pyfunc_model = self._load_pyfunc_model(self._model_uri)

	def _try_load_pipeline(self, model_uri: str) -> Any | None:
		if mlflow_transformers is None:
			logger.info("mlflow transformers extra not available; skipping pipeline load")
			return None
		try:
			pipeline = mlflow_transformers.load_model(model_uri)
			logger.info("Loaded MLflow transformers pipeline from %s", model_uri)
			return pipeline
		except Exception as exc:  # pragma: no cover - third-party failure
			logger.warning("Could not load MLflow transformers pipeline: %s", exc)
			return None

	def _load_pyfunc_model(self, model_uri: str) -> PyFuncModel | Any:
		try:
			model = mlflow.pyfunc.load_model(model_uri)
			logger.info("Loaded MLflow pyfunc model from %s", model_uri)
			return model
		except Exception as exc:  # pragma: no cover - third-party failure
			logger.exception("Failed to load MLflow pyfunc model from %s", model_uri)
			raise RuntimeError("Unable to load the MLflow transcription model.") from exc

	def _run_pipeline(self, audio_path: Path) -> str:
		result = self._pipeline(  # type: ignore[misc]
			str(audio_path), generate_kwargs=self._generate_kwargs
		)
		if isinstance(result, dict) and "text" in result:
			return str(result["text"]).strip()
		return str(result).strip()

	def _run_pyfunc(self, audio_path: Path) -> str:
		try:
			import pandas as pd
		except ImportError as exc:  # pragma: no cover - optional dep missing
			raise RuntimeError(
				"pandas is required to call the MLflow pyfunc transcription model"
			) from exc

		data = pd.DataFrame({"inputs": [str(audio_path)]})
		prediction = self._pyfunc_model.predict(data)  # type: ignore[operator]
		if isinstance(prediction, (list, tuple)) and prediction:
			return str(prediction[0]).strip()
		return str(prediction).strip()

	def _write_audio_to_disk(self, audio_bytes: bytes, content_type: str | None) -> Path:
		suffix = _CONTENT_TYPE_SUFFIX.get((content_type or "").lower(), ".wav")
		tmp = tempfile.NamedTemporaryFile(prefix="transcription-audio-", suffix=suffix, delete=False)
		tmp.write(audio_bytes)
		tmp.flush()
		tmp.close()
		return Path(tmp.name)

	def _load_generate_kwargs(self) -> dict[str, Any]:
		raw = os.getenv("MLFLOW_TRANSCRIPTION_GENERATE_KWARGS")
		if not raw:
			return dict(DEFAULT_GENERATE_KWARGS)
		try:
			value = json.loads(raw)
			if isinstance(value, dict):
				return value
		except json.JSONDecodeError as exc:
			logger.warning("Invalid JSON for MLFLOW_TRANSCRIPTION_GENERATE_KWARGS: %s", exc)
		return dict(DEFAULT_GENERATE_KWARGS)


__all__ = [
	"AMLModelLocator",
	"MLFlowTranscriptionService",
	"TranscriptionResult",
]

