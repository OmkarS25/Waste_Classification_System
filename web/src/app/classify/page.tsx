import type { Metadata } from "next";

import { Classifier } from "@/components/classify/classifier";

export const metadata: Metadata = {
  title: "Classify an image",
  description:
    "Upload a waste photo or capture one with your camera. Get a nine-class prediction, confidence distribution and disposal guidance.",
};

export default function ClassifyPage() {
  return <Classifier />;
}
