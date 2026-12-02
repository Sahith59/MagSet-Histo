import type { Metadata } from "next";
import { Suspense } from "react";
import { ModelCardView } from "@/components/models/model-views";

const MODEL_NAMES: Record<string, string> = { uni2h: "UNI2-h", "uni2h-conch": "UNI2-h + CONCH" };

interface ModelPageProps {
  params: Promise<{ id: string }>;
}

export function generateStaticParams() {
  return Object.keys(MODEL_NAMES).map((id) => ({ id }));
}

export async function generateMetadata({ params }: ModelPageProps): Promise<Metadata> {
  const { id } = await params;
  return { title: `${MODEL_NAMES[id] ?? id} model card` };
}

async function ModelCardForParams({ params }: ModelPageProps) {
  const { id } = await params;
  return <ModelCardView id={id} />;
}

export default function ModelPage({ params }: ModelPageProps) {
  return (
    <Suspense fallback={<div className="mx-auto w-full max-w-[1200px] px-4 py-8 md:px-6" aria-busy="true" />}>
      <ModelCardForParams params={params} />
    </Suspense>
  );
}
