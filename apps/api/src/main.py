"""FastAPI application exposing translation, transcription and synthetisation APIs."""

from __future__ import annotations

import io
import os
import time
from functools import lru_cache

import psutil
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware

from src import __app__, __version__, logger
from src.blob_storage import (
    BlobUploadError,
    close_blob_storage,
    ensure_blob_storage_ready,
    upload_transcription_audio,
)
from src.engines.synthetization import (
    AzureSpeechSynthesizer,
    SynthesisConfig,
    SynthesisParameters,
)
from src.engines.transcription import MLFlowTranscriptionService, load_transcription_locators
from src.engines.translation import (
    AzureInferenceTranslationAgent,
    AzureInferenceTranslationConfig,
    TranslationInput,
)


class TranslationResponse(BaseModel):
    translation: str
    model: str
    latency_ms: float


class TranscriptionResponse(BaseModel):
    text: str
    model: str
    latency_ms: float


class SynthetizePayload(BaseModel):
    text: str | None = Field(None, min_length=1)
    voice: str | None = Field("pt-BR-FranciscaNeural")
    style: str | None = None
    role: str | None = None
    language: str | None = Field(None, min_length=2)


class SynthetizeResponse(BaseModel):
    audio_base64: str
    voice: str
    audio_format: str
    ssml: str


class TranslationPayload(BaseModel):
    text: str = Field(..., min_length=1)
    source_language: str = Field(..., min_length=2)
    target_language: str = Field(..., min_length=2)

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Hello, how are you?",
                "source_language": "en",
                "target_language": "mtr"  # ISO or custom code for indigenous language
            }
        }


tags_metadata: list[dict] = [
    {
        "name": "Translation",
        "description": "Endpoints that leverage Azure AI Foundry to translate text between languages.",
    },
    {
        "name": "Transcription",
        "description": "Endpoints for speech-to-text transcription calling an Azure ML managed online endpoint.",
    },
    {
        "name": "Synthetization",
        "description": "Endpoints that call Azure AI Speech to generate SSML-based audio output.",
    },
    {
        "name": "Health",
        "description": "Health check and monitoring endpoints for the translation backend.",
    },
]


description: str = """
Language creation backend exposing three capabilities:

* Translation powered by Azure AI Inference chat completions.
* Transcription powered by an Azure ML managed online endpoint.
* Text-to-speech synthetisation powered by Azure AI Speech with SSML.
"""

app = FastAPI(
    title=__app__,
    version=__version__,
    description=description,
    openapi_tags=tags_metadata,
)


def _resolve_audio_media(audio_format: str) -> tuple[str, str]:
    token = (audio_format or "").lower()
    if "mp3" in token:
        return "mp3", "audio/mpeg"
    if "pcm" in token or "wav" in token or "riff" in token:
        return "wav", "audio/wav"
    if "ogg" in token:
        return "ogg", "audio/ogg"
    return "bin", "application/octet-stream"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache
def get_translation_agent() -> AzureInferenceTranslationAgent:
    config = AzureInferenceTranslationConfig.from_env()
    return AzureInferenceTranslationAgent(config=config)


@lru_cache
def get_transcription_service() -> MLFlowTranscriptionService:
    locators, default_locator = load_transcription_locators()
    return MLFlowTranscriptionService(locators=locators, default_locator=default_locator)


@lru_cache
def get_speech_synthesizer() -> AzureSpeechSynthesizer:
    config = SynthesisConfig.from_env()
    return AzureSpeechSynthesizer(config=config)


def _handle_dependency_error(exc: Exception) -> None:
    logger.exception("Dependency initialisation failed: %s", exc)
    raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/", tags=["Health"])
async def health_check(request: Request) -> JSONResponse:
    client_host = request.client.host if request.client else "unknown"
    logger.info("Health check endpoint called from %s", client_host)
    memory_usage = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024

    return JSONResponse(
        content={
            "title": "App Running",
            "message": "App up and running. Check content for details",
            "metadata": {
                "timestamp": time.time(),
                "memory_mb": round(memory_usage, 2),
                "version": __version__,
            },
        },
        status_code=200,
    )


@app.post("/translate", response_model=TranslationResponse, tags=["Translation"])
async def translate_text(payload: TranslationPayload) -> TranslationResponse:
    """
    Translate text between languages.

    This endpoint accepts text plus explicit source and target language codes. For indigenous
    languages you can use ISO codes when available or project-specific codes (e.g. `mtr`).

    Example Request Payload:

    ```json
    {
        "text": "Oi, tudo bem?",
        "source_language": "pt-br",
        "target_language": "mtr"
    }
    ```

    Example Response:
    ```json
    {
        "translation": "Mibi, nukan?" (or similar),
        "model": "gpt-4-1-2025-04-14-ft-10184ac4f2734eea81e6687749be99bf-matis-ft",
        "latency_ms": 1451.2878999812528
    }
    ```

    Important notes:
    - `source_language` and `target_language` must be one of: `pt-br` (**Portuguese**), `mtr` (**Matses**), `mtq` (**Matis**).
    - These codes are used to form the prompt for the model.
    - If translation fails, the endpoint returns 500 with details.
    """
    try:
        agent = get_translation_agent()
    except Exception as exc:  # pragma: no cover - defensive path
        _handle_dependency_error(exc)
    # Validate that the provided languages are among the allowed literals
    allowed_languages = {"pt-br", "mtr", "mtq"}
    if payload.source_language not in allowed_languages:
        raise HTTPException(status_code=400, detail=f"Unsupported source_language: {payload.source_language}")
    if payload.target_language not in allowed_languages:
        raise HTTPException(status_code=400, detail=f"Unsupported target_language: {payload.target_language}")

    result = agent.translate(
        TranslationInput(
            text=payload.text,
            source_language=payload.source_language,  # type: ignore
            target_language=payload.target_language,  # type: ignore
        )
    )
    return TranslationResponse(
        translation=result.translated_text,
        model=result.model,
        latency_ms=result.latency_ms,
    )


@app.post("/transcribe", response_model=TranscriptionResponse, tags=["Transcription"])
async def transcribe_audio(
    audio_file: UploadFile = File(...),
    input_language: str = Form(..., min_length=2),
    output_language: str = Form(..., min_length=2),
) -> TranscriptionResponse:
    """
    Transcribe an audio file to text.

    Accepts multipart form uploads containing:
    - `audio_file`: binary audio payload
    - `input_language`: language code for the speech in the audio (e.g. `mtr`, `mtq`)
    - `output_language`: target language for the transcription text (e.g. `pt-br`)

    Supported content types: `audio/wav`, `audio/x-wav`, `audio/mpeg`, `audio/ogg`, `audio/webm`, `audio/opus`.

    The returned transcription is produced by the managed Azure ML endpoint that matches the
    provided language pair. To translate the transcription to other languages, call `/translate`.

    Example usage (curl):

    ```bash
    curl -X POST "https://<host>/transcribe" \
        -F "audio_file=@sample.wav;type=audio/wav" \
        -F "input_language=mtr" \
        -F "output_language=pt-br"
    ```

    Example response:
    ```json
    {
        "text": "Min cadastro weskin naknenamapa bedawakin naknennuk.",
        "model": "matses-transcriber",
        "latency_ms": 842.13
    }
    ```

    Error handling:
    - 400: empty upload
    - 415: unsupported content type
    - 500: model runtime error

    Important notes:
    - `source_language` and `target_language` must be one of: `pt-br` (**Portuguese**), `mtr` (**Matses**), `mtq` (**Matis**).
    - These codes are used to form the prompt for the model.
    - If translation fails, the endpoint returns 500 with details.
    """
    try:
        service = get_transcription_service()
    except Exception as exc:  # pragma: no cover - defensive path
        _handle_dependency_error(exc)

    # Validate content type and size (example limits)
    content_type = (audio_file.content_type or "").lower()
    allowed_types = {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/ogg", "audio/webm", "audio/opus"}
    if content_type not in allowed_types:
        raise HTTPException(status_code=415, detail=f"Unsupported audio content type: {content_type}. Supported: {sorted(list(allowed_types))}")

    audio_bytes = await audio_file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio stream is empty.")

    normalised_input = input_language.strip().lower()
    normalised_output = output_language.strip().lower()

    try:
        await upload_transcription_audio(
            audio_bytes,
            filename=audio_file.filename,
            content_type=audio_file.content_type,
            language=normalised_input,
            metadata={
                "input_language": normalised_input,
                "output_language": normalised_output,
            },
        )
    except BlobUploadError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    try:
        result = await service.transcribe(
            audio_bytes,
            input_language=normalised_input,
            output_language=normalised_output,
            content_type=audio_file.content_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - propagate model errors
        logger.exception("Transcription failed: %s", exc)
        raise HTTPException(status_code=500, detail="Transcription model error: " + str(exc))
    return TranscriptionResponse(text=result.text, model=result.model, latency_ms=result.latency_ms)


@app.post("/synthetize", response_model=SynthetizeResponse, tags=["Synthetization"])
async def synthetize_text(
    payload: SynthetizePayload,
    download: bool = Query(
        False,
        description="Return the synthesised audio as a downloadable file instead of JSON metadata.",
    ),
) -> SynthetizeResponse | StreamingResponse:
    """
    Generate audio (SSML) from text using Azure Speech.

    Payload fields:
    - `text` (required unless `language` has a predefined override): text to synthesise
    - `voice` (optional): voice identifier, e.g. `en-US-JennyNeural`
    - `style` (optional): speaking style, depends on the voice (e.g. `cheerful`)
    - `role` (optional): role metadata to further modify prosody where supported
    - `language` (optional): language code (`pt-br`, `mtr`, `mtq`) to align with project conventions

    The response contains base64 audio (`audio_base64`) along with the SSML used to produce it.

    Query parameters:
    - `download`: when `true`, the endpoint returns an audio file attachment so it can be played immediately.

    SSML is useful to fine tune prosody, pronunciation and audio features. You can reuse or edit
    the returned `ssml` to reproduce or tweak audio in subsequent calls.

    Error handling:
    - 400: missing text
    - 500: Azure Speech runtime error
    """
    try:
        synthesizer = get_speech_synthesizer()
    except Exception as exc:  # pragma: no cover - defensive path
        _handle_dependency_error(exc)

    language_aliases = {
        "mtr": "mtr",
        "matses": "mtr",
        "mtq": "mtq",
        "matis": "mtq",
        "pt": "pt-br",
        "pt-br": "pt-br",
        "portuguese": "pt-br",
    }
    normalised_language: str | None = None
    if payload.language:
        candidate = payload.language.strip().lower()
        normalised_language = language_aliases.get(candidate)
        if not normalised_language:
            raise HTTPException(status_code=400, detail=f"Unsupported language: {payload.language}")

    if normalised_language and normalised_language not in {"mtr", "mtq", "pt-br"}:
        raise HTTPException(status_code=400, detail=f"Unsupported language: {payload.language}")

    text_value = payload.text.strip() if payload.text else ""
    if not text_value:
        raise HTTPException(status_code=400, detail="Synthetize text must be provided and non-empty.")

    parameters = SynthesisParameters(
        text=text_value or None,
        voice=payload.voice,
        style=payload.style,
        role=payload.role,
        language=normalised_language,
    )
    result = synthesizer.synthesize(parameters)

    if download:
        extension, media_type = _resolve_audio_media(result.audio_format)
        filename = f"synthetized_{int(time.time())}.{extension}"
        return StreamingResponse(
            io.BytesIO(result.audio_bytes),
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return SynthetizeResponse(
        audio_base64=result.audio_base64,
        voice=result.voice,
        audio_format=result.audio_format,
        ssml=result.ssml,
    )


@app.on_event("startup")
async def warmup_dependencies() -> None:
    # Warm up heavy dependencies ahead of the first request so cold starts are predictable.
    for supplier in (get_translation_agent, get_speech_synthesizer):
        try:
            supplier()
        except Exception as exc:  # pragma: no cover - defensive path
            wrapped = getattr(supplier, "__wrapped__", supplier)
            supplier_name = getattr(wrapped, "__name__", repr(supplier))
            logger.warning("Warm-up for %s failed: %s", supplier_name, exc)

    service = get_transcription_service()
    try:
        await service.ensure_ready()
    except Exception as exc:  # pragma: no cover - defensive path
        logger.warning("Warm-up for transcription service failed: %s", exc)

    try:
        await ensure_blob_storage_ready()
    except BlobUploadError as exc:  # pragma: no cover - defensive path
        logger.warning("Warm-up for blob storage failed: %s", exc)


@app.on_event("shutdown")
async def shutdown_dependencies() -> None:
    service = get_transcription_service()
    try:
        await service.close()
    except Exception as exc:  # pragma: no cover - defensive path
        logger.warning("Failed to close transcription service cleanly: %s", exc)

    try:
        await close_blob_storage()
    except Exception as exc:  # pragma: no cover - defensive path
        logger.warning("Failed to close blob storage clients cleanly: %s", exc)
