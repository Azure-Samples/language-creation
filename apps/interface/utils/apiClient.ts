import type {
  SynthetizePayload,
  SynthetizeResponse,
  TranscriptionResponse,
  TranslationPayload,
  TranslationResponse,
} from '@/types/api';

const API_BASE_URL = process.env.NEXT_PUBLIC_TRANSLATION_API_BASE_URL ?? 'http://localhost:8000';

async function buildUrl(path: string): Promise<string> {
  const trimmedBase = API_BASE_URL.replace(/\/$/, '');
  const trimmedPath = path.startsWith('/') ? path : `/${path}`;
  return `${trimmedBase}${trimmedPath}`;
}

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `Request failed with status ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export async function translateText(payload: TranslationPayload): Promise<TranslationResponse> {
  const response = await fetch(await buildUrl('/translate'), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });
  return handleResponse<TranslationResponse>(response);
}

export async function transcribeAudio(file: File): Promise<TranscriptionResponse> {
  const formData = new FormData();
  formData.append('audio_file', file);

  const response = await fetch(await buildUrl('/transcribe'), {
    method: 'POST',
    body: formData,
  });
  return handleResponse<TranscriptionResponse>(response);
}

export async function synthetizeSpeech(payload: SynthetizePayload): Promise<SynthetizeResponse> {
  const response = await fetch(await buildUrl('/synthetize'), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });
  return handleResponse<SynthetizeResponse>(response);
}
