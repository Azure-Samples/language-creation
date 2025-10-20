"""Translation helpers built around an Azure AI Foundry agent.

This module exposes a small façade that knows how to call an Azure OpenAI
deployment (a.k.a. Azure AI Foundry) to translate text between languages.  The
public surface sticks to dataclasses so our FastAPI layer can stay slim and the
behaviour is easy to unit-test.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

from azure.ai.projects import AIProjectClient
from azure.ai.agents.models import (
	AgentThreadCreationOptions,
	ListSortOrder,
	ThreadMessageOptions,
)
from azure.core.exceptions import HttpResponseError
from azure.identity import DefaultAzureCredential

from src import logger


@dataclass(frozen=True)
class TranslationInput:
	"""Value object representing the translation request."""

	text: str
	source_language: str
	target_language: str


@dataclass(frozen=True)
class TranslationOutput:
	"""Result produced by the translation agent."""

	translated_text: str
	latency_ms: float
	model: str


@dataclass(frozen=True)
class FoundryTranslationConfig:
	"""Runtime configuration collected from the environment."""

	endpoint: str
	project: str
	deployment: str
	api_version: str
	agent_id: Optional[str]
	agent_name: str
	instructions: str

	@classmethod
	def from_env(cls) -> "FoundryTranslationConfig":
		endpoint = os.getenv("AZURE_FOUNDRY_URL") or os.getenv("AZURE_OPENAI_ENDPOINT")
		project = os.getenv("AZURE_FOUNDRY_PROJECT_NAME")
		deployment = os.getenv("AZURE_FOUNDRY_TRANSLATION_DEPLOYMENT") or os.getenv(
			"AZURE_OPENAI_TRANSLATION_DEPLOYMENT"
		)
		api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")
		agent_id = os.getenv("AZURE_FOUNDRY_TRANSLATION_AGENT_ID")
		agent_name = os.getenv("AZURE_FOUNDRY_TRANSLATION_AGENT_NAME", "translation-agent")
		instructions = os.getenv(
			"AZURE_FOUNDRY_TRANSLATION_AGENT_INSTRUCTIONS",
			(
				"You are a professional translator. Translate the user-provided text from the specified "
				"source language into the specified target language. Respond with only the translated text "
				"and preserve formatting when reasonable."
			),
		)
		if not endpoint:
			raise ValueError("Azure Foundry endpoint not configured.")
		if not project:
			raise ValueError("Azure Foundry project name not configured.")
		if not deployment:
			raise ValueError("Azure Foundry deployment name not configured.")
		return cls(
			endpoint=endpoint,
			project=project,
			deployment=deployment,
			api_version=api_version,
			agent_id=agent_id,
			agent_name=agent_name,
			instructions=instructions,
		)


class FoundryTranslationAgent:
	"""Thin wrapper around Azure OpenAI chat completions used for translation."""

	def __init__(
		self,
		config: FoundryTranslationConfig,
		credential: DefaultAzureCredential | None = None,
	) -> None:
		self._config = config
		self._credential = credential or DefaultAzureCredential()
		self._project_client = AIProjectClient(
			endpoint=self._config.endpoint,
			project_name=self._config.project,
			credential=self._credential,
		)
		self._agents_client = self._project_client.agents
		self._agent_id = self._config.agent_id or self._create_agent()

	@property
	def model_name(self) -> str:
		return self._config.deployment

	def translate(self, payload: TranslationInput) -> TranslationOutput:
		if not payload.text or not payload.text.strip():
			raise ValueError("Translation text cannot be empty.")

		user_prompt = (
			f"Translate the following text from {payload.source_language} "
			f"into {payload.target_language}.\n\n{payload.text}"
		)

		logger.debug(
			"Sending translation request via Azure Foundry deployment '%s'",
			self._config.deployment,
		)

		start = time.perf_counter()
		try:
			thread = self._agents_client.threads.create(
				AgentThreadCreationOptions(
					messages=[
						ThreadMessageOptions(
							role="user",
							content=user_prompt,
						)
					]
				)
			)
			self._agents_client.runs.create_and_process(
				thread_id=thread.id,
				agent_id=self._agent_id,
				temperature=0.0,
				max_completion_tokens=1024,
			)
		except HttpResponseError as err:
			logger.exception("Azure Foundry translation failed")
			raise RuntimeError("Translation request to Azure Foundry failed.") from err

		latency_ms = (time.perf_counter() - start) * 1000

		translated_text = self._extract_latest_assistant_message(thread.id)
		if not translated_text:
			raise RuntimeError("Azure Foundry agent did not return a translation.")
		logger.debug("Translation completed in %.2f ms", latency_ms)
		return TranslationOutput(
			translated_text=translated_text.strip(),
			latency_ms=latency_ms,
			model=self._config.deployment,
		)

	@staticmethod
	def _parse_text_messages(message) -> str:
		text_messages = getattr(message, "text_messages", None)
		if not text_messages:
			return ""
		latest = text_messages[-1]
		text_value = getattr(latest, "text", None)
		if text_value and hasattr(text_value, "value"):
			return text_value.value
		return str(text_messages[-1])

	def _extract_latest_assistant_message(self, thread_id: str) -> str:
		messages = self._agents_client.messages.list(
			thread_id=thread_id,
			order=ListSortOrder.DESCENDING,
		)
		for message in messages:
			if getattr(message, "role", None) == "assistant":
				return self._parse_text_messages(message)
		return ""

	def _create_agent(self) -> str:
		logger.info(
			"Creating translation agent in project '%s' using deployment '%s'",
			self._config.project,
			self._config.deployment,
		)
		agent = self._agents_client.create_agent(
			name=self._config.agent_name,
			model=self._config.deployment,
			instructions=self._config.instructions,
		)
		return agent.id


__all__ = [
	"FoundryTranslationAgent",
	"FoundryTranslationConfig",
	"TranslationInput",
	"TranslationOutput",
]

