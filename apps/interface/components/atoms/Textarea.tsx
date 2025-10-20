import type { TextareaHTMLAttributes } from 'react';
import clsx from 'clsx';

interface TextareaProps extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  invalid?: boolean;
}

export function Textarea({ className, invalid = false, rows = 4, ...props }: TextareaProps) {
  return (
    <textarea
      className={clsx(
        'w-full rounded-lg border px-3 py-2 text-sm transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary',
        invalid ? 'border-red-500 focus-visible:outline-red-500' : 'border-neutral-faint',
        'resize-y min-h-[140px]',
        className,
      )}
      rows={rows}
      {...props}
    />
  );
}
