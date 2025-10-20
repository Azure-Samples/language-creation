import type { HTMLAttributes, ReactNode } from 'react';
import clsx from 'clsx';

interface CardProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode;
}

const baseCard = 'rounded-2xl bg-white shadow-card p-6 border border-neutral-faint flex flex-col gap-4';

export function Card({ className, children, ...props }: CardProps) {
  return (
    <div className={clsx(baseCard, className)} {...props}>
      {children}
    </div>
  );
}

interface CardHeaderProps {
  title: string;
  description?: string;
  leading?: ReactNode;
}

export function CardHeader({ title, description, leading }: CardHeaderProps) {
  return (
    <div className="flex flex-col gap-2">
      {leading}
      <h3 className="text-xl font-semibold text-neutral">{title}</h3>
      {description ? <p className="text-sm text-neutral-muted">{description}</p> : null}
    </div>
  );
}

interface CardFooterProps {
  children: ReactNode;
  justify?: 'start' | 'end' | 'between';
}

export function CardFooter({ children, justify = 'end' }: CardFooterProps) {
  const alignment: Record<typeof justify, string> = {
    start: 'justify-start',
    end: 'justify-end',
    between: 'justify-between',
  };
  return <div className={clsx('flex items-center gap-2', alignment[justify])}>{children}</div>;
}
