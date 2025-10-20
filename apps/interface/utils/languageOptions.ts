import type { SupportedLanguage } from '@/types/api';

export interface LanguageOption {
  value: SupportedLanguage;
  label: string;
  description: string;
}

export const languageOptions: LanguageOption[] = [
  { value: 'matis', label: 'Matis', description: 'Indigenous language spoken in the Amazon.' },
  { value: 'matses', label: 'Matses', description: 'Panoan language native to the Vale do Javari region.' },
  { value: 'portuguese', label: 'Portuguese', description: 'Primary language of Brazil and reference language for the project.' },
];

export function getLanguageLabel(value: SupportedLanguage): string {
  return languageOptions.find((option) => option.value === value)?.label ?? value;
}

export function isLanguagePairValid(source: SupportedLanguage, target: SupportedLanguage): boolean {
  return source !== target;
}
