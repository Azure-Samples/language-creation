import azure.cognitiveservices.speech as speechsdk


DEFAULT_SCOPE = "https://ml.azure.com/.default"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_FACTOR = 0.5
RETRY_STATUSES = {429, 500, 502, 503, 504}



FORMAT_MAP: dict[str, speechsdk.SpeechSynthesisOutputFormat] = {
	"audio-24khz-48kbitrate-mono-mp3": speechsdk.SpeechSynthesisOutputFormat.Audio24Khz48KBitRateMonoMp3,
	"riff-16khz-16bit-mono-pcm": speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm,
	"audio-16khz-32kbitrate-mono-mp3": speechsdk.SpeechSynthesisOutputFormat.Audio16Khz32KBitRateMonoMp3,
	"riff-24khz-16bit-mono-pcm": speechsdk.SpeechSynthesisOutputFormat.Riff24Khz16BitMonoPcm,
	"riff-48khz-16bit-mono-pcm": speechsdk.SpeechSynthesisOutputFormat.Riff48Khz16BitMonoPcm
}

LANGUAGE_LEXICON_RESOURCES: dict[str, tuple[str, str]] = {
	"mtr": ("src.resources.lexicon", "matses.pls"),
	"matses": ("src.resources.lexicon", "matses.pls"),
	"mtq": ("src.resources.lexicon", "matis.pls"),
	"matis": ("src.resources.lexicon", "matis.pls"),
}


def to_int(value: str | None, default: int) -> int:
	try:
		return int(value) if value is not None else default
	except ValueError:
		return default


def to_float(value: str | None, default: float) -> float:
	try:
		return float(value) if value is not None else default
	except ValueError:
		return default