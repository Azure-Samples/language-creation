"""Azure Speech Service helpers for SSML-based synthetisation."""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from typing import Optional

import azure.cognitiveservices.speech as speechsdk
from azure.identity import DefaultAzureCredential

from src import logger


_FORMAT_MAP: dict[str, speechsdk.SpeechSynthesisOutputFormat] = {
	"audio-24khz-48kbitrate-mono-mp3": speechsdk.SpeechSynthesisOutputFormat.Audio24Khz48KBitRateMonoMp3,
	"riff-16khz-16bit-mono-pcm": speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm,
	"audio-16khz-32kbitrate-mono-mp3": speechsdk.SpeechSynthesisOutputFormat.Audio16Khz32KBitRateMonoMp3,
}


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
		voice = os.getenv("AZURE_SPEECH_VOICE", "en-US-JennyNeural")
		audio_format = os.getenv(
			"AZURE_SPEECH_AUDIO_FORMAT", "audio-24khz-48kbitrate-mono-mp3"
		)
		key = os.getenv("AZURE_SPEECH_KEY")
		if not region:
			raise ValueError("Azure Speech region not configured.")
		return cls(region=region, voice=voice, audio_format=audio_format, key=key)


@dataclass(frozen=True)
class SynthesisParameters:
	"""Input settings for the synthetisation process."""

	text: str
	voice: Optional[str] = None
	style: Optional[str] = None
	role: Optional[str] = None


@dataclass(frozen=True)
class SynthesisResult:
	"""Synthetisation output returned to the API layer."""

	audio_bytes: bytes
	audio_base64: str
	voice: str
	audio_format: str
	ssml: str


class AzureSpeechSynthesizer:
	"""Produces audio output from text using SSML and Azure Speech."""

	def __init__(self, config: SynthesisConfig) -> None:
		self._config = config
		self._credential: Optional[DefaultAzureCredential]
		if config.key:
			self._credential = None
		else:
			self._credential = DefaultAzureCredential()

	@property
	def default_voice(self) -> str:
		return self._config.voice

	@property
	def audio_format(self) -> str:
		return self._config.audio_format

	def synthesize(self, parameters: SynthesisParameters) -> SynthesisResult:
		if not parameters.text or not parameters.text.strip():
			raise ValueError("No text provided for synthetisation.")

		voice = parameters.voice or self._config.voice
		if self._config.key:
			speech_config = speechsdk.SpeechConfig(
				subscription=self._config.key,
				region=self._config.region,
			)
		else:
			if not self._credential:
				raise RuntimeError("Azure credential unavailable for speech synthesis.")
			token = self._credential.get_token("https://cognitiveservices.azure.com/.default")
			speech_config = speechsdk.SpeechConfig(
				auth_token=token.token,
				region=self._config.region,
			)
		speech_config.speech_synthesis_voice_name = voice
		speech_config.set_speech_synthesis_output_format(
			_FORMAT_MAP.get(
				self._config.audio_format,
				speechsdk.SpeechSynthesisOutputFormat.Audio24Khz48KBitRateMonoMp3,
			)
		)

		ssml = self._build_ssml(parameters.text.strip(), voice, parameters)
		logger.debug("Synthesising speech with voice %s", voice)

		synthesizer = speechsdk.SpeechSynthesizer(
			speech_config=speech_config,
		)
		result = synthesizer.speak_ssml_async(ssml).get()
		reason = getattr(result, "reason", None)
		if reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
			if reason == speechsdk.ResultReason.Canceled:
				cancellation = result.cancellation_details  # type: ignore[attr-defined]
				error_code = getattr(cancellation, "error_code", None)
				error_details = getattr(cancellation, "error_details", "")
				logger.error(
					"Speech synthesis canceled error_code=%s details=%s",
					error_code,
					error_details,
				)
			else:
				logger.error("Speech synthesis failed with reason: %s", reason)
			raise RuntimeError("Azure Speech synthesis failed.")

		audio_data_raw = getattr(result, "audio_data", None)
		if not audio_data_raw:
			logger.error("Speech synthesis completed but returned no audio data")
			raise RuntimeError("Azure Speech synthesis returned empty audio data.")

		audio_data = bytes(audio_data_raw)
		encoded_audio = base64.b64encode(audio_data).decode("ascii")
		return SynthesisResult(
			audio_bytes=audio_data,
			audio_base64=encoded_audio,
			voice=voice,
			audio_format=self._config.audio_format,
			ssml=ssml,
		)

	def _build_ssml(self, text: str, voice: str, parameters: SynthesisParameters) -> str:
		"""Compose an SSML payload with optional speaking style and role."""

		style_attr = (
			f' style="{parameters.style}"' if parameters.style else ""
		)
		role_attr = f' role="{parameters.role}"' if parameters.role else ""
		ssml = (
			"<?xml version=\"1.0\" encoding=\"utf-8\"?>"
			"<speak version=\"1.0\" xmlns=\"http://www.w3.org/2001/10/synthesis\" "
			"xmlns:mstts=\"https://www.w3.org/2001/mstts\" xml:lang=\"en-US\">"
			f"<voice name=\"{voice}\"><mstts:express-as{style_attr}{role_attr}>{text}</mstts:express-as>"
			"</voice></speak>"
		)
		return ssml


__all__ = [
	"AzureSpeechSynthesizer",
	"SynthesisConfig",
	"SynthesisParameters",
	"SynthesisResult",
]

