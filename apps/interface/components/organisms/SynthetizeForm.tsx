'use client';

import type { ChangeEvent, FormEvent } from 'react';
import { useState } from 'react';

import { Button } from '@/components/atoms/Button';
import { HelperText } from '@/components/atoms/HelperText';
import { Input } from '@/components/atoms/Input';
import { Paragraph } from '@/components/atoms/Paragraph';
import { Textarea } from '@/components/atoms/Textarea';
import { FormField } from '@/components/molecules/FormField';
import { synthetizeSpeech } from '@/utils/apiClient';
import type { SynthetizePayload, SynthetizeResponse } from '@/types/api';

export function SynthetizeForm() {
  const [payload, setPayload] = useState<SynthetizePayload>({ text: '' });
  const [result, setResult] = useState<SynthetizeResponse | null>(null);
  const [error, setError] = useState('');
  const [isSubmitting, setSubmitting] = useState(false);

  function updatePayload(partial: Partial<SynthetizePayload>) {
    setPayload((current: SynthetizePayload) => ({ ...current, ...partial }));
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!payload.text.trim()) {
      setError('Text is required for synthetization.');
      return;
    }

    try {
      setSubmitting(true);
      setError('');
      const response = await synthetizeSpeech(payload);
      setResult(response);
    } catch (submissionError) {
      setError(submissionError instanceof Error ? submissionError.message : 'Synthetization failed.');
      setResult(null);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form className="flex w-full max-w-3xl flex-col gap-6" onSubmit={handleSubmit}>
      <FormField
        id="synthetize-text"
        label="Text"
        description="Write the script to convert into speech using Azure AI Speech."
        error={error}
      >
        <Textarea
          id="synthetize-text"
          value={payload.text}
          onChange={(event: ChangeEvent<HTMLTextAreaElement>) => updatePayload({ text: event.target.value })}
          placeholder="Provide the narration content that should be read out loud."
        />
      </FormField>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <FormField id="voice" label="Voice" optional>
          <Input
            id="voice"
            value={payload.voice ?? ''}
            onChange={(event: ChangeEvent<HTMLInputElement>) => updatePayload({ voice: event.target.value })}
            placeholder="e.g. pt-BR-AntonioNeural"
          />
        </FormField>
        <FormField id="style" label="Style" optional>
          <Input
            id="style"
            value={payload.style ?? ''}
            onChange={(event: ChangeEvent<HTMLInputElement>) => updatePayload({ style: event.target.value })}
            placeholder="e.g. passionate"
          />
        </FormField>
        <FormField id="role" label="Role" optional>
          <Input
            id="role"
            value={payload.role ?? ''}
            onChange={(event: ChangeEvent<HTMLInputElement>) => updatePayload({ role: event.target.value })}
            placeholder="e.g. narrator"
          />
        </FormField>
      </div>
      <div className="flex items-center gap-3">
        <Button type="submit" isLoading={isSubmitting}>
          Synthetize
        </Button>
        {result ? <Paragraph intent="muted">Audio ready in {result.audio_format}.</Paragraph> : null}
      </div>
      {result ? (
        <div className="flex flex-col gap-4 rounded-2xl border border-neutral-faint bg-white p-6">
          <Paragraph intent="muted" className="uppercase text-xs tracking-wide">
            Preview
          </Paragraph>
          <audio controls src={`data:${result.audio_format};base64,${result.audio_base64}`} className="w-full">
            Your browser does not support the audio element.
          </audio>
          <HelperText tone="neutral">Voice preset: {result.voice}</HelperText>
          <details className="rounded-lg border border-neutral-faint bg-slate-50 p-4">
            <summary className="cursor-pointer text-sm font-semibold text-neutral">View generated SSML</summary>
            <pre className="mt-2 whitespace-pre-wrap text-xs text-neutral-muted">{result.ssml}</pre>
          </details>
        </div>
      ) : null}
    </form>
  );
}
