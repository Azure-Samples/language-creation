import os
import json
from typing import Optional, Any, Literal
from string import Template

from dataclasses import dataclass
from pydantic import BaseModel

from src import logger
from src.utils import DEFAULT_SCOPE, DEFAULT_TIMEOUT_SECONDS, DEFAULT_MAX_RETRIES, DEFAULT_BACKOFF_FACTOR, to_int, to_float  # type: ignore[import]
from src.prompts import BASE_PROMPT  # type: ignore[import]


class TranslationInput(BaseModel):
	"""Value object representing the translation request."""

	text: str
	source_language: Literal['pt-br', 'mtr', 'mtq']
	target_language: Literal['pt-br', 'mtr', 'mtq']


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
	system_prompt: Template
	max_tokens: int
	temperature: float
	top_p: float
	presence_penalty: float
	frequency_penalty: float
	deployment: str | None = None

	@classmethod
	def from_env(cls) -> "AzureInferenceTranslationConfig":
		endpoint = os.getenv("AZURE_INFERENCE_ENDPOINT") or os.getenv(
			"AZURE_INFERENCE_SDK_ENDPOINT"
		)
		deployment = os.getenv("AZURE_INFERENCE_TRANSLATION_DEPLOYMENT") or os.getenv(
			"AZURE_INFERENCE_SDK_DEPLOYMENT",
			None,
		)
		max_tokens = to_int(os.getenv("AZURE_INFERENCE_TRANSLATION_MAX_TOKENS"), 1024)
		temperature = to_float(os.getenv("AZURE_INFERENCE_TRANSLATION_TEMPERATURE"), 0.3)
		top_p = to_float(os.getenv("AZURE_INFERENCE_TRANSLATION_TOP_P"), 0.95)
		presence_penalty = to_float(
			os.getenv("AZURE_INFERENCE_TRANSLATION_PRESENCE_PENALTY"),
			0.0,
		)
		frequency_penalty = to_float(
			os.getenv("AZURE_INFERENCE_TRANSLATION_FREQUENCY_PENALTY"),
			0.0,
		)
		if not endpoint:
			raise ValueError("Azure AI Inference endpoint not configured.")
		return cls(
			endpoint=endpoint,
			deployment=deployment or 'not defined',
			system_prompt=BASE_PROMPT,
			max_tokens=max_tokens,
			temperature=temperature,
			top_p=top_p,
			presence_penalty=presence_penalty,
			frequency_penalty=frequency_penalty,
		)


@dataclass(frozen=True)
class AMLModelLocator:
    """Configuration for an Azure ML online endpoint used for transcription."""

    scoring_uri: str
    api_key: str | None
    use_default_credential: bool
    scope: str
    timeout_seconds: float
    max_retries: int
    backoff_factor: float
    payload_columns: tuple[str, ...]
    params: dict[str, Any]
    model_name: str | None

    @classmethod
    def from_env(cls, prefix: str | None = None) -> "AMLModelLocator":
        prefixes = cls._normalise_prefix(prefix)

        scoring_uri = cls._read_env(
            *[f"{candidate}_TRANSCRIPTION_ENDPOINT" for candidate in prefixes],
            *[f"{candidate}_ENDPOINT" for candidate in prefixes],
            "AZUREML_TRANSCRIPTION_ENDPOINT",
            "SCORE_ENDPOINT",
        )
        if not scoring_uri:
            detail = f"prefix '{prefix}'" if prefix else "default configuration"
            raise ValueError(f"Missing Azure ML endpoint configuration for {detail}.")

        api_key = cls._read_env(
            *[f"{candidate}_TRANSCRIPTION_API_KEY" for candidate in prefixes],
            *[f"{candidate}_API_KEY" for candidate in prefixes],
            "AZUREML_TRANSCRIPTION_API_KEY",
            "API_KEY",
        )

        scope = cls._read_env(
            *[f"{candidate}_TRANSCRIPTION_SCOPE" for candidate in prefixes],
            "AZUREML_TRANSCRIPTION_SCOPE",
        ) or DEFAULT_SCOPE

        use_managed_identity_env = cls._read_env(
            *[f"{candidate}_TRANSCRIPTION_USE_MANAGED_IDENTITY" for candidate in prefixes],
            "AZUREML_TRANSCRIPTION_USE_MANAGED_IDENTITY",
        )
        if use_managed_identity_env is None:
            use_default_credential = api_key is None
        else:
            use_default_credential = use_managed_identity_env.strip().lower() in {"1", "true", "yes", "on"}

        timeout_seconds = cls._read_float(
            cls._read_env(
                *[f"{candidate}_TRANSCRIPTION_TIMEOUT_SECONDS" for candidate in prefixes],
                "AZUREML_TRANSCRIPTION_TIMEOUT_SECONDS",
            ),
            DEFAULT_TIMEOUT_SECONDS,
        )
        max_retries = cls._read_int(
            cls._read_env(
                *[f"{candidate}_TRANSCRIPTION_MAX_RETRIES" for candidate in prefixes],
                "AZUREML_TRANSCRIPTION_MAX_RETRIES",
            ),
            DEFAULT_MAX_RETRIES,
        )
        backoff_factor = cls._read_float(
            cls._read_env(
                *[f"{candidate}_TRANSCRIPTION_BACKOFF_FACTOR" for candidate in prefixes],
                "AZUREML_TRANSCRIPTION_BACKOFF_FACTOR",
            ),
            DEFAULT_BACKOFF_FACTOR,
        )

        columns_env = cls._read_env(
            *[f"{candidate}_TRANSCRIPTION_COLUMNS" for candidate in prefixes],
            "AZUREML_TRANSCRIPTION_COLUMNS",
        )
        if columns_env:
            columns = tuple(col.strip() for col in columns_env.split(",") if col.strip())
        else:
            columns = ("audio_base64",)
        if not columns:
            raise ValueError("Transcription columns configuration must include at least one column name.")

        params_env = cls._read_env(
            *[f"{candidate}_TRANSCRIPTION_PARAMS_JSON" for candidate in prefixes],
            "AZUREML_TRANSCRIPTION_PARAMS_JSON",
        )
        params: dict[str, Any] = {}
        if params_env:
            try:
                loaded = json.loads(params_env)
                if isinstance(loaded, dict):
                    params = loaded
                else:
                    logger.warning("Transcription params JSON must decode to an object; using empty params.")
            except json.JSONDecodeError as exc:
                logger.warning("Invalid JSON for transcription params: %s", exc)

        model_name = cls._read_env(
            *[f"{candidate}_TRANSCRIPTION_MODEL_NAME" for candidate in prefixes],
            *[f"{candidate}_TRANSCRIPTION_MODEL" for candidate in prefixes],
            *[f"{candidate}_MODEL_NAME" for candidate in prefixes],
            "AZUREML_TRANSCRIPTION_MODEL_NAME",
            "AZUREML_TRANSCRIPTION_MODEL",
        )

        return cls(
            scoring_uri=scoring_uri,
            api_key=api_key,
            use_default_credential=use_default_credential,
            scope=scope,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            payload_columns=columns,
            params=params,
            model_name=model_name,
        )

    @staticmethod
    def _read_env(*candidates: str | None) -> str | None:
        for key in candidates:
            if not key:
                continue
            value = os.getenv(key)
            if value:
                return value
        return None

    @staticmethod
    def _read_float(raw_value: str | None, default: float) -> float:
        if raw_value is None:
            return default
        try:
            return float(raw_value)
        except ValueError:
            logger.warning("Invalid float value '%s'. Falling back to %s", raw_value, default)
            return default

    @staticmethod
    def _read_int(raw_value: str | None, default: int) -> int:
        if raw_value is None:
            return default
        try:
            return int(raw_value)
        except ValueError:
            logger.warning("Invalid integer value '%s'. Falling back to %s", raw_value, default)
            return default

    @staticmethod
    def _normalise_prefix(prefix: str | None) -> tuple[str, ...]:
        if not prefix:
            return ()
        base = prefix.strip().upper()
        candidates: list[str] = []
        if base and not base.startswith("AZUREML_"):
            candidates.append(f"AZUREML_{base}")
        if base:
            candidates.append(base)
        # Preserve order but remove duplicates while keeping first occurrence
        seen: set[str] = set()
        unique: list[str] = []
        for candidate in candidates:
            if candidate not in seen:
                unique.append(candidate)
                seen.add(candidate)
        return tuple(unique)


@dataclass(frozen=True)
class TranscriptionResult:
    """The text extracted from an audio input."""

    text: str
    endpoint: str
    model: str
    latency_ms: float


@dataclass(frozen=True)
class SynthesisConfig:
	"""Configuration for Azure Speech synthetisation."""

	region: str
	voice: str
	audio_format: str
	key: Optional[str]

	@classmethod
	def from_env(cls) -> "SynthesisConfig":
		region = os.getenv("AZURE_SPEECH_REGION")
		voice = os.getenv("AZURE_SPEECH_VOICE", "pt-BR-FranciscaNeural")
		audio_format = os.getenv(
			"AZURE_SPEECH_AUDIO_FORMAT", "riff-24khz-16bit-mono-pcm"
		)
		key = os.getenv("AZURE_SPEECH_KEY")
		if not region:
			raise ValueError("Azure Speech region not configured.")
		return cls(region=region, voice=voice, audio_format=audio_format, key=key)


@dataclass(frozen=True)
class SynthesisParameters:
	"""Input settings for the synthetisation process."""

	text: Optional[str] = None
	voice: Optional[str] = None
	style: Optional[str] = None
	role: Optional[str] = None
	language: Optional[str] = None


@dataclass(frozen=True)
class SynthesisResult:
	"""Synthetisation output returned to the API layer."""

	audio_bytes: bytes
	audio_base64: str
	voice: str
	audio_format: str
	ssml: str