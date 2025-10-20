import { Heading } from '@/components/atoms/Heading';
import { Paragraph } from '@/components/atoms/Paragraph';
import { FeatureCard } from '@/components/molecules/FeatureCard';
import { featureRoutes } from '@/utils/navigation';

export function HomeTemplate() {
  return (
    <section className="flex flex-col gap-12">
      <header className="flex flex-col gap-5">
        <Paragraph intent="muted" className="uppercase text-xs tracking-[0.35em]">
          Azure AI workflow
        </Paragraph>
        <Heading level={1}>Language creation studio</Heading>
        <Paragraph intent="muted" className="max-w-3xl text-base">
          Discover a unified interface to transcribe audio, translate content across indigenous and Portuguese
          languages, and synthetize expressive speech. Each capability is powered by Azure services orchestrated by
          the backend.
        </Paragraph>
      </header>
      <div className="grid gap-6 md:grid-cols-2">
        {featureRoutes.map((route) => (
          <FeatureCard
            key={route.path}
            title={route.name}
            description={route.description}
            href={route.path}
            accent={route.accent}
          />
        ))}
      </div>
    </section>
  );
}
