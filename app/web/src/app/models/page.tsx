import type { Metadata } from "next";
import { ModelsIndex } from "@/components/models/model-views";

export const metadata: Metadata = { title: "Models" };

export default function ModelsPage() {
  return <ModelsIndex />;
}
