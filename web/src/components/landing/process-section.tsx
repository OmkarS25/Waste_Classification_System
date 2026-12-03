import { CameraIcon, RecycleIcon, ScanLineIcon } from "lucide-react";

import { IconTile } from "@/components/reui/icon-tile";
import { SectionHeading } from "@/components/site/section-heading";

const STEPS = [
  {
    icon: CameraIcon,
    title: "Capture",
    body: "Drop an image, pick a RealWaste sample or open your webcam. The browser posts it to your own API — never to a third party.",
  },
  {
    icon: ScanLineIcon,
    title: "Classify",
    body: "The image is resized to 299×299 and passed through InceptionV3. Nine softmax scores come back in roughly 200 ms.",
  },
  {
    icon: RecycleIcon,
    title: "Dispose",
    body: "Read the top match, the alternatives and a preparation checklist. If the model is unsure, the interface says so instead of guessing.",
  },
];

export function ProcessSection() {
  return (
    <section className="container-page py-20 sm:py-24">
      <SectionHeading
        eyebrow="How it works"
        title={
          <>
            From a photo to a{" "}
            <span className="italic text-primary">confident decision.</span>
          </>
        }
        description="Three steps, no account, no upload queue. The classifier is the only thing between your camera roll and a disposal instruction."
      />

      <div className="relative mt-12 grid gap-4 md:grid-cols-3">
        <div className="pointer-events-none absolute left-[16.6%] right-[16.6%] top-11 hidden h-px bg-gradient-to-r from-transparent via-border to-transparent md:block" />
        {STEPS.map((step, index) => (
          <div
            key={step.title}
            className="relative rounded-2xl border border-border/70 bg-card p-6 transition-colors hover:border-primary/30"
          >
            <div className="flex items-center justify-between">
              <IconTile variant="soft" size="xl" className="text-primary">
                <step.icon />
              </IconTile>
              <span className="font-display text-4xl leading-none text-muted-foreground/25">
                0{index + 1}
              </span>
            </div>
            <h3 className="mt-5 font-display text-xl">{step.title}</h3>
            <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
              {step.body}
            </p>
          </div>
        ))}
      </div>
    </section>
  );
}
