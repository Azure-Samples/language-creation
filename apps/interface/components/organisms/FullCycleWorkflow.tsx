import type { ChangeEvent, FormEvent } from 'react';
import { useId, useMemo, useState } from 'react';

import { Button } from '@/components/atoms/Button';
import { HelperText } from '@/components/atoms/HelperText';
import { Input } from '@/components/atoms/Input';
import { Paragraph } from '@/components/atoms/Paragraph';
import { Textarea } from '@/components/atoms/Textarea';
import { FormField } from '@/components/molecules/FormField';
import { LanguagePairFields } from '@/components/molecules/LanguagePairFields';
import type { FullCycleResult, SupportedLanguage } from '@/types/api';
import { synthetizeSpeech, transcribeAudio, translateText } from '@/utils/apiClient';
import { isLanguagePairValid } from '@/utils/languageOptions';

interface StepStatus {
  name: string;
  state: 'idle' | 'running' | 'done' | 'error';
  description: string;
  result?: string;
}

export function FullCycleWorkflow() {
  const fileInputId = useId();
  const [sourceLanguage, setSourceLanguage] = useState<SupportedLanguage>('matis');
  const [targetLanguage, setTargetLanguage] = useState<SupportedLanguage>('portuguese');
  const [voice, setVoice] = useState('');
  const [style, setStyle] = useState('');
  const [role, setRole] = useState('');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [steps, setSteps] = useState<StepStatus[]>(() => [
    { name: 'Transcription', state: 'idle', description: 'Convert audio to text with Azure ML.' },
    { name: 'Translation', state: 'idle', description: 'Transform transcript using Azure AI Foundry.' },
    { name: 'Synthetization', state: 'idle', description: 'Generate speech with Azure AI Speech.' },
  ]);
  const [error, setError] = useState('');
  const [isRunning, setRunning] = useState(false);
  const [result, setResult] = useState<FullCycleResult | null>(null);

  const languageError = isLanguagePairValid(sourceLanguage, targetLanguage)
    ? ''
    : 'Origin and destination languages must differ.';

  const hasActiveResult = useMemo(() => Boolean(result?.translation && result?.audio), [result]);

  function updateStepState(index: number, updater: (step: StepStatus) => StepStatus) {
    setSteps((current: StepStatus[]) => current.map((step, idx) => (idx === index ? updater(step) : step)));
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError('');
    setResult(null);

    if (!selectedFile) {
      setError('Please select an audio file to process.');
      return;
    }
    if (!isLanguagePairValid(sourceLanguage, targetLanguage)) {
      setError('Languages must be different.');
      return;
    }

    try {
      setRunning(true);
  setSteps((current: StepStatus[]) => current.map((step) => ({ ...step, state: 'idle', result: undefined })));

      updateStepState(0, (step) => ({ ...step, state: 'running' }));
      const transcription = await transcribeAudio(selectedFile);
      updateStepState(0, (step) => ({ ...step, state: 'done', result: transcription.text }));

      updateStepState(1, (step) => ({ ...step, state: 'running' }));
      const translation = await translateText({
        text: transcription.text,
        source_language: sourceLanguage,
        target_language: targetLanguage,
      });
      updateStepState(1, (step) => ({ ...step, state: 'done', result: translation.translation }));

      updateStepState(2, (step) => ({ ...step, state: 'running' }));
      const audio = await synthetizeSpeech({
        text: translation.translation,
        voice: voice || undefined,
        style: style || undefined,
        role: role || undefined,
      });
      updateStepState(2, (step) => ({ ...step, state: 'done', result: audio.voice }));

      setResult({ transcript: transcription.text, translation, audio });
    } catch (pipelineError) {
      setError(pipelineError instanceof Error ? pipelineError.message : 'Full-cycle workflow failed.');
      setSteps((current: StepStatus[]) =>
        current.map((step) => (step.state === 'running' ? { ...step, state: 'error' } : step)),
      );
    } finally {
      setRunning(false);
    }
  }

  return (
    <form className="flex w-full max-w-4xl flex-col gap-6" onSubmit={handleSubmit}>
      <LanguagePairFields
        source={sourceLanguage}
        target={targetLanguage}
        onSourceChange={setSourceLanguage}
        onTargetChange={setTargetLanguage}
        error={languageError}
      />
      <FormField
        id={fileInputId}
        label="Upload audio"
        description="Provide a recording that should be translated and synthetized."
        error={error}
      >
        <Input
          id={fileInputId}
          type="file"
          accept="audio/*"
          onChange={(event: ChangeEvent<HTMLInputElement>) => {
            const file = event.target.files?.[0] ?? null;
            setSelectedFile(file);
          }}
        />
        {selectedFile ? (
          <HelperText tone="success">Selected: {selectedFile.name}</HelperText>
        ) : (
          <HelperText>Files use the backend default audio codecs.</HelperText>
        )}
      </FormField>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <FormField id="voice-full" label="Voice" optional>
          <Input
            id="voice-full"
            value={voice}
            onChange={(event: ChangeEvent<HTMLInputElement>) => setVoice(event.target.value)}
            placeholder="Optional voice preset"
          />
        </FormField>
        <FormField id="style-full" label="Style" optional>
          <Input
            id="style-full"
            value={style}
            onChange={(event: ChangeEvent<HTMLInputElement>) => setStyle(event.target.value)}
            placeholder="Optional speaking style"
          />
        </FormField>
        <FormField id="role-full" label="Role" optional>
          <Input
            id="role-full"
            value={role}
            onChange={(event: ChangeEvent<HTMLInputElement>) => setRole(event.target.value)}
            placeholder="Optional speaker role"
          />
        </FormField>
      </div>
      <section className="flex flex-col gap-3 rounded-2xl border border-neutral-faint bg-white p-6">
        <Paragraph intent="muted" className="uppercase text-xs tracking-wide">
          Pipeline status
        </Paragraph>
        <ul className="space-y-2">
          {steps.map((step) => (
            <li
              key={step.name}
              className="flex flex-col gap-1 rounded-xl border border-neutral-faint bg-slate-50 p-3"
            >
              <div className="flex items-center justify-between">
                <span className="text-sm font-semibold text-neutral">{step.name}</span>
                <span className="text-xs uppercase text-neutral-muted">{step.state}</span>
              </div>
              <Paragraph intent="muted">{step.description}</Paragraph>
              {step.result ? (
                <Textarea value={step.result} readOnly className="min-h-[100px] bg-white" />
              ) : null}
            </li>
          ))}
        </ul>
      </section>
      <div className="flex items-center gap-3">
        <Button type="submit" isLoading={isRunning} disabled={!selectedFile}>
          Run full cycle
        </Button>
        {hasActiveResult ? <Paragraph intent="muted">Workflow complete.</Paragraph> : null}
      </div>
      {result ? (
        <section className="flex flex-col gap-6 rounded-2xl border border-neutral-faint bg-white p-6">
          <header className="flex flex-col gap-2">
            <Paragraph intent="muted" className="uppercase text-xs tracking-wide">
              Outputs
            </Paragraph>
            <Paragraph className="text-lg font-semibold">Translated & synthetized response</Paragraph>
          </header>
          <div className="grid gap-4 md:grid-cols-2">
            <article className="flex flex-col gap-2">
              <Paragraph intent="muted" className="uppercase text-xs tracking-wide">
                Transcript
              </Paragraph>
              <Textarea value={result.transcript} readOnly className="bg-slate-50" />
            </article>
            <article className="flex flex-col gap-2">
              <Paragraph intent="muted" className="uppercase text-xs tracking-wide">
                Translation
              </Paragraph>
              <Textarea value={result.translation.translation} readOnly className="bg-slate-50" />
            </article>
          </div>
          <article className="flex flex-col gap-2">
            <Paragraph intent="muted" className="uppercase text-xs tracking-wide">
              Audio preview
            </Paragraph>
            <audio
              controls
              src={`data:${result.audio.audio_format};base64,${result.audio.audio_base64}`}
              className="w-full"
            >
              Your browser does not support the audio element.
            </audio>
            <HelperText tone="neutral">Voice: {result.audio.voice}</HelperText>
          </article>
        </section>
      ) : null}
    </form>
  );
}
