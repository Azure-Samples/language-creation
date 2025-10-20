'use client';

import type { ChangeEvent, FormEvent } from 'react';
import { useId, useState } from 'react';

import { Button } from '@/components/atoms/Button';
import { HelperText } from '@/components/atoms/HelperText';
import { Input } from '@/components/atoms/Input';
import { Paragraph } from '@/components/atoms/Paragraph';
import { FormField } from '@/components/molecules/FormField';
import { transcribeAudio } from '@/utils/apiClient';

export function TranscriptionForm() {
  const fieldId = useId();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [transcript, setTranscript] = useState<string>('');
  const [error, setError] = useState<string>('');
  const [isSubmitting, setSubmitting] = useState(false);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError('');
    setTranscript('');

    if (!selectedFile) {
      setError('Please choose an audio file to transcribe.');
      return;
    }

    try {
      setSubmitting(true);
      const response = await transcribeAudio(selectedFile);
      setTranscript(response.text);
    } catch (submissionError) {
      setError(submissionError instanceof Error ? submissionError.message : 'Transcription failed.');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form className="flex w-full max-w-2xl flex-col gap-6" onSubmit={handleSubmit}>
      <FormField
        id={fieldId}
        label="Upload audio"
        description="Supported formats follow the backend capabilities exposed by the transcription API."
        error={error}
      >
        <Input
          id={fieldId}
          type="file"
          accept="audio/*"
          onChange={(event: ChangeEvent<HTMLInputElement>) => {
            const file = event.target.files?.[0] ?? null;
            setSelectedFile(file);
          }}
        />
        {selectedFile ? (
          <HelperText tone="success">Selected file: {selectedFile.name}</HelperText>
        ) : (
          <HelperText>Choose an audio recording up to your Azure ML quota limits.</HelperText>
        )}
      </FormField>
      <div className="flex items-center gap-3">
        <Button type="submit" isLoading={isSubmitting} disabled={!selectedFile}>
          Transcribe audio
        </Button>
        {transcript ? <Paragraph intent="muted">Processing complete.</Paragraph> : null}
      </div>
      {transcript ? (
        <div className="rounded-xl border border-neutral-faint bg-white p-4">
          <Paragraph intent="muted" className="uppercase text-xs tracking-wide">
            Transcript
          </Paragraph>
          <Paragraph className="mt-2 whitespace-pre-wrap">{transcript}</Paragraph>
        </div>
      ) : null}
    </form>
  );
}
