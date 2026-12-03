"use client";

import { NumberTicker } from "@/components/ui/number-ticker";
import { formatCount } from "@/lib/waste-data";

const STATS = [
  { value: 4752, label: "RealWaste images", hint: "collected in a working landfill", suffix: "" },
  { value: 9, label: "material streams", hint: "from cardboard to vegetation", suffix: "" },
  { value: 82, label: "held-out accuracy", hint: "476 unseen test images", suffix: "%" },
  { value: 22.3, label: "million parameters", hint: "InceptionV3 + custom head", suffix: "M", decimals: 1 },
];

export function StatsStrip() {
  return (
    <section className="border-y border-border/60 bg-muted/20">
      <div className="container-page grid grid-cols-2 md:grid-cols-4">
        {STATS.map((stat, index) => (
          <div
            key={stat.label}
            className={`px-4 py-8 sm:px-6 ${
              index < STATS.length - 1 ? "border-b md:border-b-0 md:border-r" : ""
            } ${index === 1 ? "border-r-0 md:border-r" : ""} border-border/60`}
          >
            <div className="font-display text-4xl tracking-tight sm:text-5xl">
              <NumberTicker
                value={stat.value}
                decimalPlaces={stat.decimals ?? 0}
                className="text-foreground"
              />
              <span className="text-primary">{stat.suffix}</span>
            </div>
            <p className="mt-2 text-sm font-medium">{stat.label}</p>
            <p className="mt-0.5 text-xs text-muted-foreground">{stat.hint}</p>
          </div>
        ))}
      </div>
      <span className="sr-only">
        {formatCount(4752)} images across nine material streams.
      </span>
    </section>
  );
}
