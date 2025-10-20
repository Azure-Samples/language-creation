import type { SelectHTMLAttributes } from 'react';
import clsx from 'clsx';

interface SelectProps extends SelectHTMLAttributes<HTMLSelectElement> {
  invalid?: boolean;
}

export function Select({ className, invalid = false, children, ...props }: SelectProps) {
  return (
    <select
      className={clsx(
        'w-full rounded-lg border bg-white px-3 py-2 text-sm transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary',
        invalid ? 'border-red-500 focus-visible:outline-red-500' : 'border-neutral-faint',
        className,
      )}
      {...props}
    >
      {children}
    </select>
  );
}
