export interface FeatureRoute {
  path: string;
  name: string;
  description: string;
  accent: 'primary' | 'secondary';
}

export const featureRoutes: FeatureRoute[] = [
  {
    path: '/transcript',
    name: 'Transcript',
    description: 'Upload audio files and obtain high-quality transcriptions powered by Azure ML.',
    accent: 'primary',
  },
  {
    path: '/translate',
    name: 'Translate',
    description: 'Transform text across supported indigenous and Portuguese languages instantly.',
    accent: 'secondary',
  },
  {
    path: '/synthetize',
    name: 'Synthetize',
    description: 'Generate expressive SSML-based speech from any prepared script.',
    accent: 'primary',
  },
  {
    path: '/full-cycle',
    name: 'Full Cycle',
    description: 'Run the entire pipeline from audio transcription to synthesized output.',
    accent: 'secondary',
  },
];
