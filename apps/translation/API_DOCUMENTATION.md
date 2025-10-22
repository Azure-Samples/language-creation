Translation Service API Documentation

Overview

This service exposes three endpoints:

- POST /translate - translate text between languages.
- POST /transcribe - upload an audio file and return the transcription.
- POST /synthetize - generate TTS audio (SSML-based) and return base64 audio.

1) POST /translate
Request JSON:
{
  "text": "string",
  "source_language": "string",
  "target_language": "string"
}

Notes:
- `source_language` and `target_language` should be language codes. For indigenous languages you may use ISO codes if available or a project standardized code (e.g., `mtr` for Mayoruna). Keep codes consistent across clients.
- The endpoint accepts short and long texts. Inputs are validated (non-empty, min lengths for codes).

Example:
{
  "text": "Hello, how are you?",
  "source_language": "en",
  "target_language": "mtr"
}

Response:
{
  "translation": "...translated text...",
  "model": "<model-name>",
  "latency_ms": 112.3
}

Errors:
- 400 Bad Request – invalid input (empty text or bad languages)
- 500 Internal Server Error – model or credentials issue

Why it matters:
- Source/target language help the model produce the correct translation for the indigenous language.

2) POST /transcribe
Payload: multipart/form-data with the file field `audio_file`.

Supported formats (Content-Type): audio/wav, audio/x-wav, audio/mpeg, audio/ogg, audio/webm, audio/opus.

Notes:
- The transcribe endpoint returns transcription text produced by the MLflow transcription model. The transcription language depends on the trained model used in the deployment. If the transcription model detects language automatically and returns metadata, you can pass the detected code into /translate.
- This endpoint does NOT automatically translate the result into another language. To translate the transcription text, call /translate with the transcription as input.

Example (curl):

curl -X POST "https://.../transcribe" -F "audio_file=@my_audio.wav;type=audio/wav"

Response:
{
  "text": "Transcribed text here..."
}

Errors:
- 400 Bad Request – empty upload
- 415 Unsupported Media Type – unsupported audio format
- 500 Internal Server Error – model runtime error

3) POST /synthetize
Request JSON:
{
  "text": "string",
  "voice": "string",
  "style": "string",
  "role": "string"
}

Voice/style/role
- `voice`: selects a voice from Azure Speech. Example values: `en-US-JennyNeural`, `en-US-GuyNeural`, or region-specific voices. You must check the Azure Speech voices list for supported languages.
- `style`: optional speaking style; typical values: `cheerful`, `empathetic`, `narration`, `newscast` (depends on voice support).
- `role`: optional role name the synthesizer uses to vary speaking style or persona; not all voices support role variations.

Response:
{
  "audio_base64": "<base64-encoded-audio>",
  "voice": "en-US-JennyNeural",
  "audio_format": "audio-24khz-48kbitrate-mono-mp3",
  "ssml": "<ssml-string>"
}

What is SSML
- SSML (Speech Synthesis Markup Language) is a markup format used to control voice selection, prosody, pronunciation, and other speech characteristics. In our API, the `ssml` field is the exact SSML string sent to Azure Speech for generation. This is useful for debugging, reproducing audio, or editing prosody/role/style ahead of batch synthesizations.

Errors:
- 400 Bad Request – missing text
- 500 Internal Server Error – Azure Speech error or misconfiguration

Security and Secrets
- Don’t bake secrets in the image; pass them as environment variables or use managed identity.

How the data is processed
- /translate: receives text -> prepares prompt -> calls the Azure AI Inference client -> returns translation + model + latency.
- /transcribe: receives audio -> writes to temp file -> model (MLflow or pipeline) transcribes -> returns text. For translation of transcription, call /translate separately.
- /synthetize: receives text & params -> builds SSML -> calls Azure Speech -> returns audio.

Examples and usage patterns
- Translate a transcription into an indigenous language:
  1) POST /transcribe (audio in Portuguese)
  2) POST /translate with source_language=`pt` and target_language=`mtr`

- Generate audio for a translated text (SSML edit): POST /synthetize

Appendix: Tips
- Include an accept header and send content-type correctly; large audio should use chunked upload or size limits must be considered server-side.
- If you need the transcription to auto-detect & translate, implement a combined endpoint in the backend that calls both services and returns the translated result.
