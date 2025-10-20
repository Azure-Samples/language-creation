import { Fragment } from 'react';

import { FormField } from '@/components/molecules/FormField';
import { Select } from '@/components/atoms/Select';
import { languageOptions } from '@/utils/languageOptions';
import type { SupportedLanguage } from '@/types/api';

interface LanguagePairFieldsProps {
  source: SupportedLanguage;
  target: SupportedLanguage;
  onSourceChange: (value: SupportedLanguage) => void;
  onTargetChange: (value: SupportedLanguage) => void;
  error?: string;
}

export function LanguagePairFields({
  source,
  target,
  onSourceChange,
  onTargetChange,
  error,
}: LanguagePairFieldsProps) {
  return (
    <Fragment>
      <FormField id="source-language" label="Origin language" description="Select the language of the input content." error={error}>
        <Select
          id="source-language"
          name="source-language"
          value={source}
          onChange={(event) => onSourceChange(event.target.value as SupportedLanguage)}
        >
          {languageOptions.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </Select>
      </FormField>
      <FormField id="target-language" label="Destination language" description="Choose the desired output language." error={error}>
        <Select
          id="target-language"
          name="target-language"
          value={target}
          onChange={(event) => onTargetChange(event.target.value as SupportedLanguage)}
        >
          {languageOptions.map((option) => (
            <option key={option.value} value={option.value} disabled={option.value === source}>
              {option.label}
            </option>
          ))}
        </Select>
      </FormField>
    </Fragment>
  );
}
