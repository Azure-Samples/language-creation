import type { Config } from 'tailwindcss';

const config: Config = {
  content: [
    './app/**/*.{js,ts,jsx,tsx}',
    './components/**/*.{js,ts,jsx,tsx}',
  ],
  theme: {
    extend: {
      colors: {
        primary: {
          DEFAULT: '#1E40AF',
          foreground: '#F8FAFC',
        },
        secondary: {
          DEFAULT: '#F97316',
          foreground: '#0F172A',
        },
        neutral: {
          DEFAULT: '#1E293B',
          subtle: '#334155',
          muted: '#64748B',
          faint: '#E2E8F0',
        },
      },
      boxShadow: {
        card: '0 10px 30px rgba(15, 23, 42, 0.12)',
      },
    },
  },
  plugins: [],
};

export default config;
