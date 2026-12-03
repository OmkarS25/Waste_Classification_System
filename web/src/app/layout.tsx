import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono, Instrument_Serif } from "next/font/google";

import "./globals.css";
import { SiteHeader } from "@/components/site/site-header";
import { SiteFooter } from "@/components/site/site-footer";
import { ThemeProvider } from "@/components/site/theme-provider";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";

const sans = Geist({
  variable: "--font-sans",
  subsets: ["latin"],
  display: "swap",
});

const mono = Geist_Mono({
  variable: "--font-mono",
  subsets: ["latin"],
  display: "swap",
});

const display = Instrument_Serif({
  variable: "--font-display",
  subsets: ["latin"],
  weight: "400",
  style: ["normal", "italic"],
  display: "swap",
});

export const metadata: Metadata = {
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000",
  ),
  title: {
    default: "EcoLens — Waste classification, explained",
    template: "%s · EcoLens",
  },
  description:
    "An InceptionV3 computer-vision system that sorts waste into nine RealWaste material streams, rebuilt as a fast, accessible web product with a live classifier, dataset insights and a disposal guide.",
  keywords: [
    "waste classification",
    "RealWaste",
    "computer vision",
    "InceptionV3",
    "recycling",
    "Next.js",
    "shadcn",
    "Base UI",
  ],
  authors: [{ name: "Omkar" }],
  openGraph: {
    title: "EcoLens — Waste classification, explained",
    description:
      "Photograph a piece of waste, get a material prediction, confidence breakdown and disposal guidance.",
    type: "website",
    siteName: "EcoLens",
  },
  twitter: {
    card: "summary_large_image",
    title: "EcoLens — Waste classification, explained",
    description:
      "A live InceptionV3 waste classifier with dataset insights and a disposal guide.",
  },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f7faf7" },
    { media: "(prefers-color-scheme: dark)", color: "#0b1210" },
  ],
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${sans.variable} ${mono.variable} ${display.variable} h-full antialiased`}
    >
      <body className="flex min-h-svh flex-col">
        <ThemeProvider>
          <TooltipProvider>
            <SiteHeader />
            <main className="flex-1">{children}</main>
            <SiteFooter />
            <Toaster position="bottom-right" richColors closeButton />
          </TooltipProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
