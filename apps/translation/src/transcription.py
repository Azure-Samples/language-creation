"""Utilities to call the Azure ML transcription endpoint."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from asyncio import Lock
from dataclasses import dataclass
from typing import Any

from aiohttp import ClientError, ClientResponseError, ClientSession, ClientTimeout
from azure.core.credentials import AccessToken
from azure.identity import CredentialUnavailableError
from azure.identity.aio import DefaultAzureCredential

from src import logger

_DEFAULT_SCOPE = "https://ml.azure.com/.default"
_DEFAULT_TIMEOUT_SECONDS = 60.0
_DEFAULT_MAX_RETRIES = 3
_DEFAULT_BACKOFF_FACTOR = 0.5
_RETRY_STATUSES = {429, 500, 502, 503, 504}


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

        scope = (
            cls._read_env(
                *[f"{candidate}_TRANSCRIPTION_SCOPE" for candidate in prefixes],
                "AZUREML_TRANSCRIPTION_SCOPE",
            )
            or _DEFAULT_SCOPE
        )

        use_managed_identity_env = cls._read_env(
            *[
                f"{candidate}_TRANSCRIPTION_USE_MANAGED_IDENTITY"
                for candidate in prefixes
            ],
            "AZUREML_TRANSCRIPTION_USE_MANAGED_IDENTITY",
        )
        if use_managed_identity_env is None:
            use_default_credential = api_key is None
        else:
            use_default_credential = use_managed_identity_env.strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }

        timeout_seconds = cls._read_float(
            cls._read_env(
                *[
                    f"{candidate}_TRANSCRIPTION_TIMEOUT_SECONDS"
                    for candidate in prefixes
                ],
                "AZUREML_TRANSCRIPTION_TIMEOUT_SECONDS",
            ),
            _DEFAULT_TIMEOUT_SECONDS,
        )
        max_retries = cls._read_int(
            cls._read_env(
                *[f"{candidate}_TRANSCRIPTION_MAX_RETRIES" for candidate in prefixes],
                "AZUREML_TRANSCRIPTION_MAX_RETRIES",
            ),
            _DEFAULT_MAX_RETRIES,
        )
        backoff_factor = cls._read_float(
            cls._read_env(
                *[
                    f"{candidate}_TRANSCRIPTION_BACKOFF_FACTOR"
                    for candidate in prefixes
                ],
                "AZUREML_TRANSCRIPTION_BACKOFF_FACTOR",
            ),
            _DEFAULT_BACKOFF_FACTOR,
        )

        columns_env = cls._read_env(
            *[f"{candidate}_TRANSCRIPTION_COLUMNS" for candidate in prefixes],
            "AZUREML_TRANSCRIPTION_COLUMNS",
        )
        if columns_env:
            columns = tuple(
                col.strip() for col in columns_env.split(",") if col.strip()
            )
        else:
            columns = ("audio_base64",)
        if not columns:
            raise ValueError(
                "Transcription columns configuration must include at least one column name."
            )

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
                    logger.warning(
                        "Transcription params JSON must decode to an object; using empty params."
                    )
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
            logger.warning(
                "Invalid float value '%s'. Falling back to %s", raw_value, default
            )
            return default

    @staticmethod
    def _read_int(raw_value: str | None, default: int) -> int:
        if raw_value is None:
            return default
        try:
            return int(raw_value)
        except ValueError:
            logger.warning(
                "Invalid integer value '%s'. Falling back to %s", raw_value, default
            )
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


class MLFlowTranscriptionService:
    """Routes transcription requests to Azure ML managed online endpoints."""

    def __init__(
        self,
        locators: dict[tuple[str, str], AMLModelLocator],
        default_locator: AMLModelLocator | None = None,
    ) -> None:
        if not locators and default_locator is None:
            raise ValueError(
                "At least one Azure ML transcription model must be configured."
            )

        self._locators = {
            (self._normalise_language(src), self._normalise_language(dst)): locator
            for (src, dst), locator in locators.items()
        }
        self._default_locator = default_locator
        self._session_lock = Lock()
        self._session: ClientSession | None = None
        self._token_lock = Lock()
        self._credential: DefaultAzureCredential | None = None
        self._access_tokens: dict[str, AccessToken] = {}
        self._token_margin_seconds = 60

        use_managed_identity = any(
            locator.use_default_credential for locator in self._locators.values()
        ) or (default_locator.use_default_credential if default_locator else False)

        if use_managed_identity:
            try:
                self._credential = DefaultAzureCredential()
            except Exception as exc:  # pragma: no cover - azure identity failure
                logger.warning("DefaultAzureCredential initialisation failed: %s", exc)
                if not any(locator.api_key for locator in self._locators.values()) and (
                    default_locator is None or default_locator.api_key is None
                ):
                    raise RuntimeError(
                        "Unable to configure Azure ML transcription client. Provide API keys or configure a managed identity."
                    ) from exc

        endpoints = ", ".join(
            {locator.scoring_uri for locator in self._locators.values()}
        )
        logger.debug("Azure ML transcription configured with endpoints: %s", endpoints)

    async def ensure_ready(self) -> None:
        """Initialise the HTTP session and credentials ahead of the first request."""

        await self._ensure_session()
        locator = self._first_managed_identity_locator()
        if locator is not None:
            await self._ensure_token(locator)

    async def close(self) -> None:
        """Dispose the HTTP session and credential."""

        if self._session is not None:
            await self._session.close()
            self._session = None
        if self._credential is not None:
            await self._credential.close()
            self._credential = None
        self._access_tokens.clear()

    async def transcribe(
        self,
        audio_bytes: bytes,
        input_language: str,
        output_language: str,
        content_type: str | None = None,  # noqa: ARG002 - retained for compatibility
    ) -> TranscriptionResult:
        if not audio_bytes:
            raise ValueError("Audio stream is empty.")

        locator = self._select_locator(input_language, output_language)
        payload = self._build_payload(audio_bytes, locator)
        headers = await self._build_headers(locator)
        session = await self._ensure_session()

        logger.debug(
            "Submitting audio payload (%d bytes) to Azure ML endpoint %s for %s->%s",
            len(audio_bytes),
            locator.scoring_uri,
            input_language,
            output_language,
        )
        start_time = time.perf_counter()
        body, content_type_header = await self._post_with_retries(
            session, locator, payload, headers
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        text = self._parse_response_body(body, content_type_header)
        logger.debug(
            "Received transcription response from %s in %.2f ms with %d characters",
            locator.scoring_uri,
            latency_ms,
            len(text),
        )
        model_name = locator.model_name or f"{input_language}->{output_language}"
        return TranscriptionResult(
            text=text,
            endpoint=locator.scoring_uri,
            model=model_name,
            latency_ms=latency_ms,
        )

    async def _ensure_session(self) -> ClientSession:
        async with self._session_lock:
            if self._session is None:
                timeout = ClientTimeout(total=self._resolve_timeout())
                self._session = ClientSession(timeout=timeout)
            return self._session

    def _resolve_timeout(self) -> float:
        if self._locators:
            return max(locator.timeout_seconds for locator in self._locators.values())
        if self._default_locator is not None:
            return self._default_locator.timeout_seconds
        return _DEFAULT_TIMEOUT_SECONDS

    def _build_payload(
        self, audio_bytes: bytes, locator: AMLModelLocator
    ) -> dict[str, Any]:
        encoded_audio = base64.b64encode(audio_bytes).decode("utf-8")
        data_row = [encoded_audio] + [None] * (len(locator.payload_columns) - 1)
        return {
            "input_data": {
                "columns": list(locator.payload_columns),
                "index": [0],
                "data": [data_row],
            },
            "params": locator.params,
        }

    async def _build_headers(self, locator: AMLModelLocator) -> dict[str, str]:
        authorization = await self._get_authorization_header(locator)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if authorization:
            headers["Authorization"] = authorization
        return headers

    async def _get_authorization_header(self, locator: AMLModelLocator) -> str | None:
        if locator.api_key:
            return f"Bearer {locator.api_key}"
        if not locator.use_default_credential:
            return None
        token = await self._ensure_token(locator)
        return f"Bearer {token.token}"

    async def _ensure_token(self, locator: AMLModelLocator) -> AccessToken:
        scope = locator.scope
        async with self._token_lock:
            token = self._access_tokens.get(scope)
            if token and token.expires_on - self._token_margin_seconds > time.time():
                return token
            if self._credential is None:
                raise RuntimeError(
                    "Managed identity was not configured for the Azure ML transcription client."
                )
            try:
                token = await self._credential.get_token(scope)
            except CredentialUnavailableError as exc:
                logger.exception("Managed identity credential unavailable: %s", exc)
                raise RuntimeError(
                    "Managed identity is unavailable for Azure ML transcription."
                ) from exc
            except Exception as exc:  # pragma: no cover - azure identity failure
                logger.exception(
                    "Failed to obtain access token for Azure ML transcription: %s", exc
                )
                raise RuntimeError(
                    "Unable to acquire access token for Azure ML transcription endpoint."
                ) from exc
            self._access_tokens[scope] = token
            return token

    async def _post_with_retries(
        self,
        session: ClientSession,
        locator: AMLModelLocator,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[bytes, str | None]:
        attempt = 0
        while True:
            try:
                async with session.post(
                    locator.scoring_uri, json=payload, headers=headers
                ) as response:
                    body = await response.read()
                    if 200 <= response.status < 300:
                        return body, response.headers.get("Content-Type")
                    if (
                        response.status in _RETRY_STATUSES
                        and attempt < locator.max_retries
                    ):
                        wait_time = self._compute_backoff(locator, attempt)
                        logger.warning(
                            "Azure ML transcription transient error %s for %s. Retrying in %.2fs",
                            response.status,
                            locator.scoring_uri,
                            wait_time,
                        )
                        await asyncio.sleep(wait_time)
                        attempt += 1
                        continue
                    detail = body.decode("utf-8", errors="ignore")
                    logger.exception(
                        "Azure ML transcription endpoint %s returned %s: %s",
                        locator.scoring_uri,
                        response.status,
                        detail,
                    )
                    raise RuntimeError(
                        f"Azure ML endpoint error {response.status}: {detail}"
                    )
            except (ClientResponseError, ClientError, asyncio.TimeoutError) as exc:
                if attempt < locator.max_retries:
                    wait_time = self._compute_backoff(locator, attempt)
                    logger.warning(
                        "Azure ML transcription request to %s failed (%s). Retrying in %.2fs",
                        locator.scoring_uri,
                        exc,
                        wait_time,
                    )
                    await asyncio.sleep(wait_time)
                    attempt += 1
                    continue
                logger.exception(
                    "Failed to call Azure ML transcription endpoint %s: %s",
                    locator.scoring_uri,
                    exc,
                )
                raise RuntimeError(
                    "Could not reach the Azure ML transcription endpoint."
                ) from exc

    def _compute_backoff(self, locator: AMLModelLocator, attempt: int) -> float:
        base = max(locator.backoff_factor, 0)
        return base * (2**attempt)

    def _parse_response_body(self, body: bytes, content_type: str | None) -> str:
        if not body:
            raise RuntimeError(
                "Azure ML transcription endpoint returned an empty response."
            )
        payload: Any | None = None
        if content_type and "json" in content_type.lower():
            try:
                payload = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                payload = None
        if payload is None:
            try:
                payload = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError:
                payload = None
        if payload is not None:
            text = self._extract_text(payload)
            if text:
                return self._ensure_plain_text(text)
            fallback = self._find_first_string(payload)
            if fallback:
                return self._ensure_plain_text(fallback)
            raise RuntimeError(
                f"Unable to extract transcription text from response: {payload}"
            )
        text = body.decode("utf-8", errors="ignore").strip()
        if not text:
            raise RuntimeError(
                "Azure ML transcription endpoint returned an empty response."
            )
        return self._ensure_plain_text(text)

    def _extract_text(self, payload: Any) -> str:
        if isinstance(payload, dict):
            for key in ("text", "transcription", "output", "result"):
                value = payload.get(key)
                if value:
                    return self._coerce_text(value)
                predictions = payload.get("predictions")
                if isinstance(predictions, list) and predictions:
                    return self._extract_text(predictions[0])
            data = payload.get("data")
            if isinstance(data, list) and data:
                return self._extract_text(data[0])
        elif isinstance(payload, list) and payload:
            return self._extract_text(payload[0])
        return ""

    @staticmethod
    def _coerce_text(value: Any) -> str:
        if isinstance(value, dict):
            return ""
        if isinstance(value, (list, tuple)) and value:
            return str(value[0]).strip()
        return str(value).strip()

    def _find_first_string(self, payload: Any) -> str:
        if isinstance(payload, str):
            return payload.strip()
        if isinstance(payload, dict):
            for value in payload.values():
                candidate = self._find_first_string(value)
                if candidate:
                    return candidate
        elif isinstance(payload, (list, tuple, set)):
            for item in payload:
                candidate = self._find_first_string(item)
                if candidate:
                    return candidate
        return ""

    def _ensure_plain_text(self, text: str) -> str:
        stripped = text.strip()
        if not stripped:
            return stripped
        if stripped[0] in "[{" and stripped[-1] in "]}":
            try:
                nested = json.loads(stripped)
            except json.JSONDecodeError:
                return stripped
            nested_text = self._extract_text(nested)
            if nested_text:
                return self._ensure_plain_text(nested_text)
            fallback = self._find_first_string(nested)
            if fallback:
                return self._ensure_plain_text(fallback)
        return stripped

    def _select_locator(
        self, input_language: str, output_language: str
    ) -> AMLModelLocator:
        key = (
            self._normalise_language(input_language),
            self._normalise_language(output_language),
        )
        if key in self._locators:
            return self._locators[key]
        if self._default_locator is not None:
            return self._default_locator
        available = (
            ", ".join(f"{src}->{dst}" for src, dst in sorted(self._locators)) or "none"
        )
        raise ValueError(
            f"No transcription model configured for {input_language}->{output_language}. Available pairs: {available}."
        )

    def _first_managed_identity_locator(self) -> AMLModelLocator | None:
        for locator in self._locators.values():
            if locator.use_default_credential:
                return locator
        if self._default_locator and self._default_locator.use_default_credential:
            return self._default_locator
        return None

    @staticmethod
    def _normalise_language(language: str) -> str:
        return language.strip().lower()


_LANGUAGE_MODEL_BINDINGS: tuple[tuple[str, str, str], ...] = (
    ("mtr", "pt-br", "AZUREML_MATSES"),
    ("mtq", "pt-br", "AZUREML_MATIS"),
)


def load_transcription_locators() -> (
    tuple[dict[tuple[str, str], AMLModelLocator], AMLModelLocator | None]
):
    """Load transcription model locators from the environment.

    Returns a mapping keyed by (input_language, output_language) and an optional default locator.
    """

    registry: dict[tuple[str, str], AMLModelLocator] = {}
    missing_pairs: list[str] = []

    for input_language, output_language, prefix in _LANGUAGE_MODEL_BINDINGS:
        try:
            locator = AMLModelLocator.from_env(prefix=prefix)
        except ValueError as exc:
            missing_pairs.append(
                f"{input_language}->{output_language} ({prefix}) - {exc}"
            )
            continue
        registry[(input_language, output_language)] = locator

    default_locator: AMLModelLocator | None
    try:
        default_locator = AMLModelLocator.from_env()
    except ValueError:
        default_locator = None

    if missing_pairs:
        for detail in missing_pairs:
            logger.warning("Transcription model configuration missing for %s", detail)

    if not registry and default_locator is None:
        raise ValueError(
            "No Azure ML transcription models configured. Provide environment variables for at least one model."
        )

    return registry, default_locator


__all__ = [
    "AMLModelLocator",
    "MLFlowTranscriptionService",
    "TranscriptionResult",
    "load_transcription_locators",
]
