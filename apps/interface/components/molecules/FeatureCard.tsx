import Link from 'next/link';
import clsx from 'clsx';

import { Card, CardFooter, CardHeader } from '@/components/atoms/Card';
import { Paragraph } from '@/components/atoms/Paragraph';

interface FeatureCardProps {
  title: string;
  description: string;
  href: string;
  accent?: 'primary' | 'secondary';
}

export function FeatureCard({ title, description, href, accent = 'primary' }: FeatureCardProps) {
  return (
    <Card className={clsx('transition hover:-translate-y-1 hover:shadow-xl border border-transparent', accent === 'primary' ? 'bg-white' : 'bg-slate-50')}>
      <CardHeader title={title} description={description} />
      <CardFooter justify="between">
        <Paragraph intent="muted">Explore the full experience.</Paragraph>
        <Link
          href={href}
          className={clsx(
            'inline-flex items-center rounded-lg px-4 py-2 text-sm font-semibold shadow-sm transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2',
            accent === 'primary'
              ? 'bg-primary text-primary-foreground hover:bg-primary/90 focus-visible:outline-primary'
              : 'bg-secondary text-secondary-foreground hover:bg-secondary/90 focus-visible:outline-secondary',
          )}
        >
          Open
        </Link>
      </CardFooter>
    </Card>
  );
}
