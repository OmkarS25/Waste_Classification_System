import {
  AppleIcon,
  CupSodaIcon,
  FileTextIcon,
  GlassWaterIcon,
  LeafIcon,
  PackageIcon,
  ShirtIcon,
  Trash2Icon,
  WrenchIcon,
  type LucideIcon,
} from "lucide-react";

import type { WasteStream } from "@/lib/waste-data";

const ICONS: Record<WasteStream["icon"], LucideIcon> = {
  package: PackageIcon,
  apple: AppleIcon,
  glass: GlassWaterIcon,
  wrench: WrenchIcon,
  trash: Trash2Icon,
  file: FileTextIcon,
  cup: CupSodaIcon,
  shirt: ShirtIcon,
  leaf: LeafIcon,
};

export function StreamIcon({
  icon,
  className,
}: {
  icon: WasteStream["icon"];
  className?: string;
}) {
  const Icon = ICONS[icon];
  return <Icon className={className} />;
}
