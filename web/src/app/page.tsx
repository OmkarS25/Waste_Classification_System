import { Hero } from "@/components/landing/hero";
import { StatsStrip } from "@/components/landing/stats-strip";
import { MaterialMarquee } from "@/components/landing/material-marquee";
import { ProcessSection } from "@/components/landing/process-section";
import { StreamGrid } from "@/components/landing/stream-grid";
import { FeatureBento } from "@/components/landing/feature-bento";
import { ModelTeaser } from "@/components/landing/model-teaser";
import { FaqSection } from "@/components/landing/faq-section";
import { CallToAction } from "@/components/landing/call-to-action";

export default function HomePage() {
  return (
    <div className="overflow-x-clip">
      <Hero />
      <StatsStrip />
      <MaterialMarquee />
      <ProcessSection />
      <StreamGrid />
      <FeatureBento />
      <ModelTeaser />
      <FaqSection />
      <CallToAction />
    </div>
  );
}
