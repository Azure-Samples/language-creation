import type { InputHTMLAttributes } from 'react';
import clsx from 'clsx';

export interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  invalid?: boolean;
}

export function Input({ className, invalid = false, ...props }: InputProps) {
  return (
    <input
      className={clsx(
        'w-full rounded-lg border px-3 py-2 text-sm transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary',
        invalid ? 'border-red-500 focus-visible:outline-red-500' : 'border-neutral-faint',
        className,
      )}
      {...props}
    />
  );
}
