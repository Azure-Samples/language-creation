"""Azure Speech Service helpers for SSML synthetisation with lexicon support."""

from __future__ import annotations

import base64
import hashlib
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Optional
import xml.etree.ElementTree as ET

import importlib.resources as resources

import azure.cognitiveservices.speech as speechsdk
from azure.identity import DefaultAzureCredential

from src import logger
from src.utils import FORMAT_MAP, LANGUAGE_LEXICON_RESOURCES  # type: ignore[import]
from src.schemas import SynthesisConfig, SynthesisParameters, SynthesisResult


@lru_cache(maxsize=None)
def _load_lexicon_resource(package: str, filename: str) -> Optional[str]:
	try:
		resource = resources.files(package).joinpath(filename)
	except (FileNotFoundError, ModuleNotFoundError):
		return None
	try:
		with resources.as_file(resource) as handle:
			temporary_path = Path(handle)
			target_dir = Path(tempfile.gettempdir()) / "language_creation_lexicons"
			target_dir.mkdir(parents=True, exist_ok=True)
			digest = hashlib.sha256(f"{package}:{filename}".encode("utf-8")).hexdigest()
			target_name = f"{digest}{Path(filename).suffix}"
			target_path = target_dir / target_name
			if not target_path.exists():
				shutil.copyfile(temporary_path, target_path)
			return str(target_path.resolve())
	except FileNotFoundError:
		return None


@lru_cache(maxsize=None)
def _load_lexicon_entries(language: str) -> tuple[tuple[str, int, str], ...]:
	spec = LANGUAGE_LEXICON_RESOURCES.get(language)
	if not spec:
		return ()
	package, filename = spec
	lexicon_path = _load_lexicon_resource(package, filename)
	if not lexicon_path:
		logger.warning("Lexicon resource missing for language %s", language)
		return ()
	try:
		tree = ET.parse(lexicon_path)
	except (ET.ParseError, FileNotFoundError) as exc:
		logger.warning("Unable to parse lexicon %s: %s", lexicon_path, exc)
		return ()
	root = tree.getroot()
	ns = "{http://www.w3.org/2005/01/pronunciation-lexicon}"
	entries: list[tuple[str, int, str]] = []
	seen: set[str] = set()
	for lexeme in root.findall(f"{ns}lexeme"):
		grapheme_el = lexeme.find(f"{ns}grapheme")
		phoneme_el = lexeme.find(f"{ns}phoneme")
		if grapheme_el is None or phoneme_el is None:
			continue
		phoneme_text = (phoneme_el.text or "").strip()
		if not phoneme_text:
			continue
		surface_forms = [grapheme_el.text or ""]
		for alias_el in lexeme.findall(f"{ns}alias"):
			surface_forms.append(alias_el.text or "")
		for surface in surface_forms:
			if not surface.strip():
				continue
			key = surface.lower()
			if key in seen:
				continue
			seen.add(key)
			entries.append((key, len(surface), phoneme_text))
	entries.sort(key=lambda item: item[1], reverse=True)
	return tuple(entries)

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
		raw_language = (parameters.language or "").strip() or None
		language_key = raw_language.lower() if raw_language else None
		speech_locale = self._normalise_locale(raw_language)
		text = parameters.text.strip() if parameters.text else ""
		if not text:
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
		if speech_locale:
			speech_config.speech_synthesis_language = speech_locale
		speech_config.set_speech_synthesis_output_format(
			FORMAT_MAP.get(
				self._config.audio_format,
				speechsdk.SpeechSynthesisOutputFormat.Riff24Khz16BitMonoPcm,
			)
		)

		text_with_phonemes = self._apply_inline_phonemes(text, language_key)
		ssml = self._build_ssml(text_with_phonemes, voice, parameters)
		if language_key:
			logger.debug(
				"Synthesising speech with voice %s using lexicon for %s",
				voice,
				language_key,
			)
		else:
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
		speech_locale = self._normalise_locale(parameters.language)
		voice_locale = self._extract_voice_locale(voice)
		root_lang = speech_locale or voice_locale or "en-US"
		ssml = (
			"<?xml version=\"1.0\" encoding=\"utf-8\"?>"
			"<speak version=\"1.0\" xmlns=\"http://www.w3.org/2001/10/synthesis\" "
			"xmlns:mstts=\"https://www.w3.org/2001/mstts\" xml:lang=\""
			f"{root_lang}"
			"\">"
			f"<voice name=\"{voice}\"><mstts:express-as{style_attr}{role_attr}>{text}</mstts:express-as>"
			"</voice></speak>"
		)
		return ssml

	def _apply_inline_phonemes(self, text: str, language_key: Optional[str]) -> str:
		if not text or not language_key:
			return text
		entries = _load_lexicon_entries(language_key)
		if not entries:
			return text
		lower_text = text.lower()
		result: list[str] = []
		index = 0
		matches = 0
		while index < len(text):
			matched = False
			for key, size, phoneme in entries:
				if lower_text.startswith(key, index):
					segment = text[index:index + size]
					result.append(
						f'<phoneme alphabet="ipa" ph="{phoneme}">{segment}</phoneme>'
					)
					index += size
					matched = True
					matches += 1
					break
			if not matched:
				result.append(text[index])
				index += 1
		if matches:
			logger.debug(
				"Applied %s inline phoneme mappings for language %s",
				matches,
				language_key,
			)
		return "".join(result)

	@staticmethod
	def _normalise_locale(locale: Optional[str]) -> Optional[str]:
		if not locale:
			return None
		candidate = locale.strip()
		if not candidate:
			return None
		if "-" not in candidate:
			return None
		parts = candidate.split("-")
		if len(parts) < 2:
			return None
		primary = parts[0].lower()
		region = parts[1].upper()
		return f"{primary}-{region}"

	@classmethod
	def _extract_voice_locale(cls, voice: str) -> Optional[str]:
		parts = voice.split("-")
		if len(parts) >= 2:
			return cls._normalise_locale(f"{parts[0]}-{parts[1]}")
		return None


__all__ = [
	"AzureSpeechSynthesizer",
	"SynthesisConfig",
	"SynthesisParameters",
	"SynthesisResult",
]

