import { Marquee } from "@/components/ui/marquee";
import { StreamIcon } from "@/components/site/stream-icon";
import { WASTE_STREAMS } from "@/lib/waste-data";

export function MaterialMarquee() {
  return (
    <div className="border-b border-border/60 bg-background/40">
      <Marquee
        pauseOnHover
        repeat={2}
        className="[--duration:46s] [--gap:2.5rem] py-3"
      >
        {WASTE_STREAMS.map((stream) => (
          <div
            key={stream.slug}
            className="flex items-center gap-2 text-xs text-muted-foreground"
          >
            <span
              className={`grid size-5 place-items-center rounded-md ${stream.tint}`}
            >
              <StreamIcon icon={stream.icon} className="size-3" />
            </span>
            <span className="font-medium text-foreground">{stream.label}</span>
            <span className="text-muted-foreground/50">/</span>
            <span>{stream.short}</span>
          </div>
        ))}
      </Marquee>
    </div>
  );
}
