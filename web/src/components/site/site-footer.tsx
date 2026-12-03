import Link from "next/link";
import { ArrowUpRightIcon, DatabaseIcon } from "lucide-react";

import { Logo } from "@/components/site/logo";
import { Badge } from "@/components/ui/badge";
import { GITHUB_URL, NAV_LINKS } from "@/lib/waste-data";

const API_DOCS_URL = `${(
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000"
).replace(/\/$/, "")}/docs`;

const RESOURCES = [
  { label: "RealWaste dataset", href: GITHUB_URL, external: true },
  { label: "API reference", href: API_DOCS_URL, external: true },
  { label: "Training recipe", href: "/model#pipeline", external: false },
  { label: "Legacy Streamlit app", href: "/model#legacy", external: false },
];

export function SiteFooter() {
  return (
    <footer className="mt-24 border-t border-border/60 bg-muted/25">
      <div className="container-page py-14">
        <div className="grid gap-10 lg:grid-cols-[1.4fr_1fr_1fr_1.2fr]">
          <div className="space-y-4">
            <Logo />
            <p className="max-w-xs text-sm leading-relaxed text-muted-foreground">
              A computer-vision assistant for the nine material streams in the
              RealWaste dataset, rebuilt as a modern web product.
            </p>
            <div className="flex flex-wrap gap-1.5">
              <Badge variant="outline">Next.js 16</Badge>
              <Badge variant="outline">shadcn · Base UI</Badge>
              <Badge variant="outline">ReUI registry</Badge>
            </div>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-[0.18em] text-foreground">
              Explore
            </h3>
            <ul className="mt-4 space-y-2.5 text-sm">
              {NAV_LINKS.map((link) => (
                <li key={link.href}>
                  <Link
                    href={link.href}
                    className="text-muted-foreground transition-colors hover:text-foreground"
                  >
                    {link.label}
                  </Link>
                </li>
              ))}
            </ul>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-[0.18em] text-foreground">
              Resources
            </h3>
            <ul className="mt-4 space-y-2.5 text-sm">
              {RESOURCES.map((item) => (
                <li key={item.label}>
                  {item.external ? (
                    <a
                      href={item.href}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-muted-foreground transition-colors hover:text-foreground"
                    >
                      {item.label}
                      <ArrowUpRightIcon className="size-3" />
                    </a>
                  ) : (
                    <Link
                      href={item.href}
                      className="text-muted-foreground transition-colors hover:text-foreground"
                    >
                      {item.label}
                    </Link>
                  )}
                </li>
              ))}
            </ul>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-[0.18em] text-foreground">
              Stack
            </h3>
            <ul className="mt-4 space-y-2.5 text-sm text-muted-foreground">
              <li>Frontend · Next.js + Tailwind v4</li>
              <li>Behaviour · Base UI</li>
              <li>Registries · shadcn + ReUI</li>
              <li>Inference · FastAPI + Keras 3</li>
            </ul>
            <a
              href={GITHUB_URL}
              target="_blank"
              rel="noreferrer"
              className="mt-5 inline-flex items-center gap-2 text-sm text-muted-foreground transition-colors hover:text-foreground"
            >
              <DatabaseIcon className="size-4" />
              Source dataset
            </a>
          </div>
        </div>

        <div className="mt-12 flex flex-col gap-3 border-t border-border/60 pt-6 text-xs text-muted-foreground sm:flex-row sm:items-center sm:justify-between">
          <p>© 2026 EcoLens. Built on the RealWaste dataset.</p>
          <p>
            82% held-out accuracy · Not a substitute for your municipality&apos;s
            rules.
          </p>
        </div>
      </div>
    </footer>
  );
}
