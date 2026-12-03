"use client";

import { useRouter } from "next/navigation";
import {
  BarChart3Icon,
  BookOpenIcon,
  CpuIcon,
  ExternalLinkIcon,
  HomeIcon,
  ScanLineIcon,
} from "lucide-react";

import {
  Command,
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
  CommandSeparator,
  CommandShortcut,
} from "@/components/ui/command";
import { WASTE_STREAMS, GITHUB_URL } from "@/lib/waste-data";
import { API_URL } from "@/lib/api";
import { StreamIcon } from "@/components/site/stream-icon";

const PAGES = [
  { href: "/", label: "Overview", icon: HomeIcon, shortcut: "G O" },
  { href: "/classify", label: "Classify an image", icon: ScanLineIcon, shortcut: "G C" },
  { href: "/insights", label: "Dataset insights", icon: BarChart3Icon, shortcut: "G I" },
  { href: "/model", label: "Model card", icon: CpuIcon, shortcut: "G M" },
  { href: "/guide", label: "Disposal guide", icon: BookOpenIcon, shortcut: "G D" },
];

export function CommandPalette({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const router = useRouter();

  const go = (href: string) => {
    onOpenChange(false);
    router.push(href);
  };

  return (
    <CommandDialog
      open={open}
      onOpenChange={onOpenChange}
      title="Command palette"
      description="Jump to a page or a waste stream."
      className="max-w-xl"
    >
      <Command>
        <CommandInput placeholder="Search pages, materials, actions..." />
        <CommandList className="max-h-[22rem]">
          <CommandEmpty>No results found.</CommandEmpty>
          <CommandGroup heading="Pages">
            {PAGES.map((page) => (
              <CommandItem
                key={page.href}
                value={`${page.label} ${page.href}`}
                onSelect={() => go(page.href)}
              >
                <page.icon className="size-4 text-muted-foreground" />
                {page.label}
                <CommandShortcut>{page.shortcut}</CommandShortcut>
              </CommandItem>
            ))}
          </CommandGroup>
          <CommandSeparator />
          <CommandGroup heading="Material streams">
            {WASTE_STREAMS.map((stream) => (
              <CommandItem
                key={stream.slug}
                value={`${stream.label} ${stream.short} ${stream.slug}`}
                onSelect={() => go(`/guide#${stream.slug}`)}
              >
                <span
                  className={`grid size-5 place-items-center rounded-md ${stream.tint}`}
                >
                  <StreamIcon icon={stream.icon} className="size-3" />
                </span>
                {stream.label}
                <span className="ml-auto text-xs text-muted-foreground">
                  {stream.bin}
                </span>
              </CommandItem>
            ))}
          </CommandGroup>
          <CommandSeparator />
          <CommandGroup heading="External">
            <CommandItem
              value="api docs swagger openapi"
              onSelect={() => {
                onOpenChange(false);
                window.open(`${API_URL}/docs`, "_blank", "noopener");
              }}
            >
              <ExternalLinkIcon className="size-4 text-muted-foreground" />
              API documentation
            </CommandItem>
            <CommandItem
              value="dataset github realwaste source"
              onSelect={() => {
                onOpenChange(false);
                window.open(GITHUB_URL, "_blank", "noopener");
              }}
            >
              <ExternalLinkIcon className="size-4 text-muted-foreground" />
              RealWaste dataset on GitHub
            </CommandItem>
          </CommandGroup>
        </CommandList>
      </Command>
    </CommandDialog>
  );
}
