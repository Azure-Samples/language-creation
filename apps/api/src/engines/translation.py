"""Translation helpers backed by Azure AI Inference chat completions."""

from __future__ import annotations

import os
import time
from typing import Literal
from string import Template
from dataclasses import dataclass
from pydantic import BaseModel

from azure.ai.inference import ChatCompletionsClient
from azure.ai.inference.models import SystemMessage, UserMessage
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
from azure.identity import DefaultAzureCredential

from src import logger
from src.prompts import BASE_PROMPT, PROMPT_MATSES, PROMPT_MATIS  # type: ignore[import]
from src.schemas import TranslationInput, TranslationOutput, AzureInferenceTranslationConfig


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

		system_prompt = self._config.system_prompt.substitute(language=payload.target_language)
		if payload.target_language.lower() == "matses":
			system_prompt += PROMPT_MATSES
		else:
			system_prompt += PROMPT_MATIS

		user_prompt = (
			f"Translate the following text from {payload.source_language} "
			f"into {payload.target_language}.\n\n{payload.text.strip()}"
		)
		messages = [
			SystemMessage(content=system_prompt),
			UserMessage(content=user_prompt),
		]
		start = time.perf_counter()
		try:
			response = self._client.complete(
				messages=messages,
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
			model=self._config.deployment,  # type: ignore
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
			return content
		return ""

	@property
	def model_name(self) -> str:
		return self._config.deployment or "unknown"


__all__ = [
	"AzureInferenceTranslationAgent",
	"AzureInferenceTranslationConfig",
	"TranslationInput",
	"TranslationOutput",
]

