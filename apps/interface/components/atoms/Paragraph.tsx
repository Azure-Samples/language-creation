import type { ReactNode } from 'react';
import clsx from 'clsx';

interface ParagraphProps {
  children: ReactNode;
  intent?: 'default' | 'muted';
  className?: string;
}

const intentStyles: Record<NonNullable<ParagraphProps['intent']>, string> = {
  default: 'text-neutral leading-relaxed',
  muted: 'text-neutral-muted leading-relaxed',
};

export function Paragraph({ children, intent = 'default', className }: ParagraphProps) {
  return <p className={clsx(intentStyles[intent], className)}>{children}</p>;
}
