import { TranslationForm } from '@/components/organisms/TranslationForm';
import { PageTemplate } from '@/components/templates/PageTemplate';

export default function TranslatePage() {
  return (
    <PageTemplate
      eyebrow="Translation"
      title="Translate indigenous and Portuguese content"
      description="Bridge language gaps by calling the Azure AI Foundry translation endpoint with curated prompts."
    >
      <TranslationForm />
    </PageTemplate>
  );
}
