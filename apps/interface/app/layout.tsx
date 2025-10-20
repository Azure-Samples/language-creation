import type { Metadata } from 'next';
import type { ReactNode } from 'react';

import './globals.css';
import { SiteLayout } from '@/components/templates/SiteLayout';

export const metadata: Metadata = {
  title: 'Language Creation Studio',
  description: 'Azure-powered orchestration for transcription, translation, and synthetization workflows.',
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <SiteLayout>{children}</SiteLayout>
      </body>
    </html>
  );
}
