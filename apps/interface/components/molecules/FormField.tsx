import type { ReactNode } from 'react';
import clsx from 'clsx';

import { HelperText } from '@/components/atoms/HelperText';
import { Label } from '@/components/atoms/Label';

interface FormFieldProps {
  id: string;
  label: string;
  description?: string;
  error?: string;
  optional?: boolean;
  children: ReactNode;
  className?: string;
}

export function FormField({
  id,
  label,
  description,
  error,
  optional = false,
  children,
  className,
}: FormFieldProps) {
  return (
    <div className={clsx('flex flex-col gap-2', className)}>
      <Label htmlFor={id} optional={optional}>
        {label}
      </Label>
      {description ? <HelperText>{description}</HelperText> : null}
      {children}
      {error ? <HelperText tone="error">{error}</HelperText> : null}
    </div>
  );
}
