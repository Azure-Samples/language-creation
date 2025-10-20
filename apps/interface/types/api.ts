export type SupportedLanguage = 'matis' | 'matses' | 'portuguese';

export interface TranslationPayload {
  text: string;
  source_language: SupportedLanguage;
  target_language: SupportedLanguage;
}

export interface TranslationResponse {
  translation: string;
  model: string;
  latency_ms: number;
}

export interface TranscriptionResponse {
  text: string;
}

export interface SynthetizePayload {
  text: string;
  voice?: string | null;
  style?: string | null;
  role?: string | null;
}

export interface SynthetizeResponse {
  audio_base64: string;
  voice: string;
  audio_format: string;
  ssml: string;
}

export interface FullCycleResult {
  transcript: string;
  translation: TranslationResponse;
  audio: SynthetizeResponse;
}
