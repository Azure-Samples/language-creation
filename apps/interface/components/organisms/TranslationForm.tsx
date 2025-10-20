'use client';

import type { ChangeEvent, FormEvent } from 'react';
import { useState } from 'react';

import { Button } from '@/components/atoms/Button';
import { HelperText } from '@/components/atoms/HelperText';
import { Paragraph } from '@/components/atoms/Paragraph';
import { Textarea } from '@/components/atoms/Textarea';
import { FormField } from '@/components/molecules/FormField';
import { LanguagePairFields } from '@/components/molecules/LanguagePairFields';
import { isLanguagePairValid, languageOptions } from '@/utils/languageOptions';
import { translateText } from '@/utils/apiClient';
import type { SupportedLanguage, TranslationResponse } from '@/types/api';

export function TranslationForm() {
  const [sourceLanguage, setSourceLanguage] = useState<SupportedLanguage>('matis');
  const [targetLanguage, setTargetLanguage] = useState<SupportedLanguage>('portuguese');
  const [text, setText] = useState('');
  const [result, setResult] = useState<TranslationResponse | null>(null);
  const [error, setError] = useState('');
  const [isSubmitting, setSubmitting] = useState(false);

  const languageError = isLanguagePairValid(sourceLanguage, targetLanguage)
    ? ''
    : 'Origin and destination languages must differ.';

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!isLanguagePairValid(sourceLanguage, targetLanguage)) {
      return;
    }
    if (!text.trim()) {
      setError('Text to translate is required.');
      return;
    }

    try {
      setSubmitting(true);
      setError('');
      const response = await translateText({
        text,
        source_language: sourceLanguage,
        target_language: targetLanguage,
      });
      setResult(response);
    } catch (submissionError) {
      setError(submissionError instanceof Error ? submissionError.message : 'Translation failed.');
      setResult(null);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form className="flex w-full max-w-3xl flex-col gap-6" onSubmit={handleSubmit}>
      <LanguagePairFields
        source={sourceLanguage}
        target={targetLanguage}
        onSourceChange={(value) => {
          setSourceLanguage(value);
          if (value === targetLanguage) {
            const alternative = languageOptions.find((option) => option.value !== value)?.value ?? targetLanguage;
            setTargetLanguage(alternative);
          }
        }}
        onTargetChange={(value) => setTargetLanguage(value)}
        error={languageError}
      />
      <FormField
        id="text-to-translate"
        label="Text to translate"
        description="Paste or type the content that should be translated by Azure AI Foundry."
        error={error}
      >
        <Textarea
          id="text-to-translate"
          name="text"
          placeholder="Provide the content you wish to translate."
          value={text}
          onChange={(event: ChangeEvent<HTMLTextAreaElement>) => setText(event.target.value)}
        />
      </FormField>
      <div className="flex items-center gap-3">
        <Button type="submit" isLoading={isSubmitting}>
          Translate
        </Button>
        {result ? <Paragraph intent="muted">Completed in {Math.round(result.latency_ms)} ms.</Paragraph> : null}
      </div>
      {result ? (
        <div className="rounded-2xl border border-neutral-faint bg-white p-6">
          <div className="flex flex-col gap-2">
            <Paragraph intent="muted" className="uppercase text-xs tracking-wide">
              Translation
            </Paragraph>
            <Paragraph className="whitespace-pre-wrap text-lg leading-relaxed">{result.translation}</Paragraph>
            <HelperText tone="neutral">Model: {result.model}</HelperText>
          </div>
        </div>
      ) : null}
    </form>
  );
}
