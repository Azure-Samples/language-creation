import { FullCycleWorkflow } from '@/components/organisms/FullCycleWorkflow';
import { PageTemplate } from '@/components/templates/PageTemplate';

export default function FullCyclePage() {
  return (
    <PageTemplate
      eyebrow="Full cycle"
      title="Run end-to-end translation and synthetization"
      description="Upload an audio file to execute the full pipeline from transcription to translated speech generation."
    >
      <FullCycleWorkflow />
    </PageTemplate>
  );
}
