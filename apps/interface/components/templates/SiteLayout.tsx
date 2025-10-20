import Link from 'next/link';
import type { ReactNode } from 'react';

import { featureRoutes } from '@/utils/navigation';

interface SiteLayoutProps {
  children: ReactNode;
}

export function SiteLayout({ children }: SiteLayoutProps) {
  return (
    <div className="flex min-h-screen flex-col bg-slate-100">
      <header className="border-b border-neutral-faint bg-white">
        <div className="mx-auto flex w-full max-w-6xl items-center justify-between px-6 py-5">
          <Link href="/" className="text-xl font-bold text-primary">
            Language Creation Studio
          </Link>
          <nav className="hidden gap-6 text-sm font-medium text-neutral-muted md:flex">
            {featureRoutes.map((route) => (
              <Link key={route.path} href={route.path} className="transition hover:text-primary">
                {route.name}
              </Link>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col px-6 py-10">
        {children}
      </main>
      <footer className="border-t border-neutral-faint bg-white">
        <div className="mx-auto flex w-full max-w-6xl items-center justify-between px-6 py-6 text-sm text-neutral-muted">
          <span>&copy; {new Date().getFullYear()} Language Creation Initiative.</span>
          <span>Powered by Azure AI.</span>
        </div>
      </footer>
    </div>
  );
}
