import { SynthetizeForm } from '@/components/organisms/SynthetizeForm';
import { PageTemplate } from '@/components/templates/PageTemplate';

export default function SynthetizePage() {
  return (
    <PageTemplate
      eyebrow="Synthetization"
      title="Generate expressive speech with Azure AI Speech"
      description="Craft SSML-ready audio with voice, style, and role configuration for translated narratives."
    >
      <SynthetizeForm />
    </PageTemplate>
  );
}
