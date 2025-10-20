import type { ReactNode } from 'react';

import { Heading } from '@/components/atoms/Heading';
import { Paragraph } from '@/components/atoms/Paragraph';

interface PageTemplateProps {
  title: string;
  description: string;
  children: ReactNode;
  eyebrow?: string;
}

export function PageTemplate({ title, description, children, eyebrow }: PageTemplateProps) {
  return (
    <section className="flex flex-col gap-10">
      <header className="flex flex-col gap-4">
        {eyebrow ? <Paragraph intent="muted" className="uppercase text-xs tracking-[0.3em]">{eyebrow}</Paragraph> : null}
        <Heading level={1}>{title}</Heading>
        <Paragraph intent="muted" className="max-w-2xl">
          {description}
        </Paragraph>
      </header>
      <div className="flex flex-col gap-8">{children}</div>
    </section>
  );
}
