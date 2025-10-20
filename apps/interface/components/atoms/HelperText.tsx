import type { ReactNode } from 'react';
import clsx from 'clsx';

interface HelperTextProps {
  children: ReactNode;
  tone?: 'neutral' | 'error' | 'success';
}

const toneStyles: Record<NonNullable<HelperTextProps['tone']>, string> = {
  neutral: 'text-xs text-neutral-muted',
  error: 'text-xs text-red-600',
  success: 'text-xs text-emerald-600',
};

export function HelperText({ children, tone = 'neutral' }: HelperTextProps) {
  return <span className={clsx('block mt-1', toneStyles[tone])}>{children}</span>;
}
