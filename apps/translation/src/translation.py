"""Translation helpers backed by Azure AI Inference chat completions."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from azure.ai.inference import ChatCompletionsClient
from azure.ai.inference.models import SystemMessage, UserMessage
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
from azure.identity import DefaultAzureCredential

from src import logger


def _to_int(value: str | None, default: int) -> int:
	try:
		return int(value) if value is not None else default
	except ValueError:
		return default


def _to_float(value: str | None, default: float) -> float:
	try:
		return float(value) if value is not None else default
	except ValueError:
		return default


@dataclass(frozen=True)
class TranslationInput:
	"""Value object representing the translation request."""

	text: str
	source_language: str
	target_language: str


@dataclass(frozen=True)
class TranslationOutput:
	"""Result produced by the translation client."""

	translated_text: str
	latency_ms: float
	model: str


@dataclass(frozen=True)
class AzureInferenceTranslationConfig:
	"""Settings required to call Azure AI Inference chat completions."""

	endpoint: str
	deployment: str
	system_prompt: str
	max_tokens: int
	temperature: float
	top_p: float
	presence_penalty: float
	frequency_penalty: float

	@classmethod
	def from_env(cls) -> "AzureInferenceTranslationConfig":
		endpoint = os.getenv("AZURE_INFERENCE_ENDPOINT") or os.getenv(
			"AZURE_INFERENCE_SDK_ENDPOINT"
		)
		deployment = os.getenv("AZURE_INFERENCE_TRANSLATION_DEPLOYMENT") or os.getenv(
			"AZURE_INFERENCE_SDK_DEPLOYMENT",
			"Llama-4-Maverick-17B-128E-Instruct-FP8",
		)
		system_prompt = os.getenv(
			"AZURE_INFERENCE_TRANSLATION_SYSTEM_PROMPT",
			"You are a professional translator. Translate text between the provided language pair.",
		)
		max_tokens = _to_int(os.getenv("AZURE_INFERENCE_TRANSLATION_MAX_TOKENS"), 1024)
		temperature = _to_float(os.getenv("AZURE_INFERENCE_TRANSLATION_TEMPERATURE"), 0.3)
		top_p = _to_float(os.getenv("AZURE_INFERENCE_TRANSLATION_TOP_P"), 0.95)
		presence_penalty = _to_float(
			os.getenv("AZURE_INFERENCE_TRANSLATION_PRESENCE_PENALTY"),
			0.0,
		)
		frequency_penalty = _to_float(
			os.getenv("AZURE_INFERENCE_TRANSLATION_FREQUENCY_PENALTY"),
			0.0,
		)
		if not endpoint:
			raise ValueError("Azure AI Inference endpoint not configured.")
		if not deployment:
			raise ValueError("Azure AI Inference deployment name not configured.")
		return cls(
			endpoint=endpoint,
			deployment=deployment,
			system_prompt=system_prompt,
			max_tokens=max_tokens,
			temperature=temperature,
			top_p=top_p,
			presence_penalty=presence_penalty,
			frequency_penalty=frequency_penalty,
		)


class AzureInferenceTranslationAgent:
	"""Wrapper around Azure AI Inference chat completions to translate text."""

	def __init__(
		self,
		config: AzureInferenceTranslationConfig,
		credential: DefaultAzureCredential | AzureKeyCredential | None = None,
	) -> None:
		self._config = config
		self._credential = credential or self._resolve_credential()
		self._client = ChatCompletionsClient(
			endpoint=self._config.endpoint,
			credential=self._credential,
		)

	def translate(self, payload: TranslationInput) -> TranslationOutput:
		if not payload.text or not payload.text.strip():
			raise ValueError("Translation text cannot be empty.")

		user_prompt = (
			f"Translate the following text from {payload.source_language} "
			f"into {payload.target_language}.\n\n{payload.text.strip()}"
		)
		messages = [
			SystemMessage(content=self._config.system_prompt),
			UserMessage(content=user_prompt),
		]

		logger.debug(
			"Requesting translation via Azure AI Inference deployment '%s'",
			self._config.deployment,
		)
		start = time.perf_counter()
		try:
			response = self._client.complete(
				messages=messages,
				model=self._config.deployment,
				max_tokens=self._config.max_tokens,
				temperature=self._config.temperature,
				top_p=self._config.top_p,
				presence_penalty=self._config.presence_penalty,
				frequency_penalty=self._config.frequency_penalty,
			)
		except HttpResponseError as exc:
			logger.exception("Azure AI Inference translation request failed")
			raise RuntimeError("Translation request to Azure AI Inference failed.") from exc

		latency_ms = (time.perf_counter() - start) * 1000
		translated_text = self._extract_text(response)
		if not translated_text:
			raise RuntimeError("Azure AI Inference did not return translated text.")
		logger.debug("Translation completed in %.2f ms", latency_ms)
		return TranslationOutput(
			translated_text=translated_text,
			latency_ms=latency_ms,
			model=self._config.deployment,
		)

	def _resolve_credential(self) -> DefaultAzureCredential | AzureKeyCredential:
		api_key = os.getenv("AZURE_INFERENCE_SDK_KEY")
		if api_key:
			logger.debug("Using AzureKeyCredential for Azure AI Inference client")
			return AzureKeyCredential(api_key)
		logger.debug("Using DefaultAzureCredential for Azure AI Inference client")
		return DefaultAzureCredential()

	@staticmethod
	def _extract_text(response) -> str:
		choices = getattr(response, "choices", None)
		if not choices:
			return ""
		for choice in choices:
			message = getattr(choice, "message", None)
			if not message:
				continue
			content = getattr(message, "content", None)
			if not content:
				continue
			text_fragments: list[str] = []
			for item in content:
				text_value = getattr(item, "text", None)
				if text_value:
					text_fragments.append(str(text_value))
			if text_fragments:
				return "".join(text_fragments).strip()
		return ""

	@property
	def model_name(self) -> str:
		return self._config.deployment


__all__ = [
	"AzureInferenceTranslationAgent",
	"AzureInferenceTranslationConfig",
	"TranslationInput",
	"TranslationOutput",
]

