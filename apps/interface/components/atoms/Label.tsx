import type { LabelHTMLAttributes } from 'react';
import clsx from 'clsx';

interface LabelProps extends LabelHTMLAttributes<HTMLLabelElement> {
  optional?: boolean;
}

export function Label({ children, className, optional = false, ...props }: LabelProps) {
  return (
    <label className={clsx('text-sm font-medium text-neutral flex items-center gap-1', className)} {...props}>
      {children}
      {optional ? <span className="text-xs text-neutral-muted">(optional)</span> : null}
    </label>
  );
}
