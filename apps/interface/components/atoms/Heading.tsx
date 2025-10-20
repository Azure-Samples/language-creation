import type { ReactNode } from 'react';
import clsx from 'clsx';

type HeadingLevel = 1 | 2 | 3 | 4 | 5 | 6;

interface HeadingProps {
  level?: HeadingLevel;
  children: ReactNode;
  className?: string;
}

const sizeMap: Record<HeadingLevel, string> = {
  1: 'text-4xl md:text-5xl font-bold',
  2: 'text-3xl md:text-4xl font-semibold',
  3: 'text-2xl font-semibold',
  4: 'text-xl font-semibold',
  5: 'text-lg font-medium',
  6: 'text-base font-medium',
};

const baseClasses = 'tracking-tight text-neutral';

export function Heading({ level = 2, children, className }: HeadingProps) {
  const Tag = `h${level}` as const;
  return <Tag className={clsx(baseClasses, sizeMap[level], className)}>{children}</Tag>;
}
