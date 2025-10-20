import { TranscriptionForm } from '@/components/organisms/TranscriptionForm';
import { PageTemplate } from '@/components/templates/PageTemplate';

export default function TranscriptPage() {
  return (
    <PageTemplate
      eyebrow="Transcription"
      title="Transcribe speech with Azure ML"
      description="Submit audio recordings and obtain accurate transcriptions accessible for translation or reviews."
    >
      <TranscriptionForm />
    </PageTemplate>
  );
}
