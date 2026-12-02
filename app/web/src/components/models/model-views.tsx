"use client";

import clsx from "clsx";
import Link from "next/link";
import type { ReactNode } from "react";
import { ArrowUpRight } from "lucide-react";
import { AnimatedNumber } from "@/components/ui/animated-number";
import { Notice, Spinner } from "@/components/ui/misc";
import { Tilt } from "@/components/ui/tilt";
import type { ModelCard } from "@/lib/api";
import { evaluationSource } from "@/lib/decision";
import { formatF1, formatRate, formatSd } from "@/lib/format";
import { FINAL_LABELS, SHORT_NAMES } from "@/lib/labels";
import { useApiStatus } from "@/lib/store/api-status";
import { ArchitectureDiagram } from "./architecture-diagram";
import { RecallChart } from "./recall-chart";

const STATUS_LABEL = { ready: "Ready", loading: "Loading", unavailable: "Unavailable" } as const;

function useCards(): { cards: ModelCard[] | null; state: ReactNode } {
  const models = useApiStatus((s) => s.models);
  const modelsError = useApiStatus((s) => s.modelsError);
  const connection = useApiStatus((s) => s.connection);
  const mode = useApiStatus((s) => s.mode);
  if (models) return { cards: models, state: null };
  if (modelsError || (mode === "live" && connection === "offline")) {
    return {
      cards: null,
      state: (
        <Notice tone="danger" title="Model cards are unavailable">
          {modelsError?.action ?? "The API is offline. Model cards load as soon as it responds."}
        </Notice>
      ),
    };
  }
  return {
    cards: null,
    state: (
      <p role="status" className="flex items-center gap-2 text-ui text-ink-2">
        <Spinner /> Loading model cards from the API.
      </p>
    ),
  };
}

function MockCardNotice() {
  const mode = useApiStatus((s) => s.mode);
  if (mode !== "mock") return null;
  return (
    <Notice tone="info" title="Mock model cards">
      The figures mirror the December 2026 Lang-protocol report so the layout can be judged with real magnitudes. The
      live API&apos;s cards are the reference.
    </Notice>
  );
}

function EvaluationSourceNotice({ card }: { card: ModelCard }) {
  const source = evaluationSource(card);
  if (source.kind === "own") return null;
  return (
    <Notice tone="caution" title={source.kind === "reference" ? "Reference figures" : "Interim deployment model"} className="max-w-[80ch]">
      {source.kind === "reference"
        ? `These figures come from the closest measured model (${source.referenceName}), not from this exact model.`
        : "These figures may not describe this interim model exactly."}
      {source.noHeldOutEstimate ? " This deployed model has no held-out estimate of its own." : ""} The notes below say how
      they were measured.
    </Notice>
  );
}

function ProvenanceChip({ splits }: { splits: number }) {
  return (
    <span className="inline-flex rounded-full bg-surface px-2.5 py-0.5 text-cap font-semibold text-ink-2 shadow-[0_0_0_1px_var(--rule)]">
      Test, mean of {splits} patient splits
    </span>
  );
}

function StatusChip({ status }: { status: ModelCard["status"] }) {
  return (
    <span
      className={clsx(
        "inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-cap font-semibold",
        status === "ready" ? "bg-benign-wash text-benign" : "bg-caution-wash text-caution",
      )}
    >
      {STATUS_LABEL[status]}
    </span>
  );
}

function Summary({ card }: { card: ModelCard }) {
  const e = card.evaluation;
  const rows: [string, string, string][] = [
    ["Five-category accuracy", formatRate(e.five_category_accuracy), "Exact answer among benign and the four carcinoma types."],
    ["Standard deviation over splits", formatSd(e.sd_five_category, e.five_category_accuracy), "Spread of five-category accuracy across the patient splits."],
    ["Binary accuracy", formatRate(e.binary_accuracy), "Benign versus malignant only; it is not five-category accuracy."],
    ["Macro F1", formatF1(e.macro_f1), "Average F1 over the five classes, each class weighted equally."],
    ["Prediction unit", e.unit, "Each photo is scored on its own."],
  ];
  return (
    <table className="w-full border-collapse text-ui">
      <caption className="sr-only">Evaluation summary for {card.name}</caption>
      <tbody>
        {rows.map(([label, value, note]) => (
          <tr key={label} className="border-t border-rule align-baseline first:border-t-0">
            <th scope="row" className="py-3 pr-4 text-left font-semibold text-ink">
              {label}
              <span className="block text-cap font-normal text-ink-3">{note}</span>
            </th>
            <td className="tabular py-3 text-right font-serif text-[30px] leading-none text-ink whitespace-nowrap">{value}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function percentRange(lower: number, upper: number): string {
  return `${Math.round(lower * 100)}–${Math.round(upper * 100)}%`;
}

function CalibrationTable({ card }: { card: ModelCard }) {
  const calibration = card.evaluation.confidence_calibration;
  if (!calibration || calibration.bins.length === 0) return null;
  return (
    <div className="card p-5">
      <h3 className="text-ui font-semibold text-ink">Confidence vs accuracy</h3>
      <p className="mt-0.5 text-cap text-ink-3">Source: {calibration.source}</p>
      <table className="mt-4 w-full border-collapse text-ui">
        <caption className="sr-only">Share of test answers that were right in each confidence band, {card.name}</caption>
        <thead>
          <tr className="text-left text-cap text-ink-3">
            <th scope="col" className="pr-4 pb-2 font-semibold">Confidence</th>
            <th scope="col" className="pb-2 font-semibold">Answers right</th>
            <th scope="col" className="pb-2 text-right font-semibold">Test photos</th>
          </tr>
        </thead>
        <tbody>
          {calibration.bins.map((bin) => (
            <tr key={bin.lower} className="border-t border-rule">
              <th scope="row" className="tabular py-2.5 pr-4 text-left font-semibold whitespace-nowrap text-ink">
                {percentRange(bin.lower, bin.upper)}
              </th>
              <td className="w-full py-2.5 pr-4">
                <span className="flex items-center gap-3">
                  <span aria-hidden="true" className="relative h-2.5 flex-1 overflow-hidden rounded-full bg-sunken shadow-track">
                    <span
                      className="absolute inset-y-0 left-0 rounded-full bg-[linear-gradient(180deg,color-mix(in_oklab,var(--accent)_80%,white),var(--accent))]"
                      style={{ width: `${Math.min(100, Math.max(0, bin.accuracy * 100))}%` }}
                    />
                    <span
                      className="absolute inset-y-0 w-px bg-ink-3/60"
                      style={{ left: `${((bin.lower + bin.upper) / 2) * 100}%` }}
                    />
                  </span>
                  <span className="tabular w-16 text-right text-ink">{formatRate(bin.accuracy)}</span>
                </span>
              </td>
              <td className="tabular py-2.5 text-right whitespace-nowrap text-ink-2">
                {bin.photos.toLocaleString("en-US")} <span className="text-ink-3">({Math.round(bin.share * 100)}%)</span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-3 text-cap text-ink-3">
        Confidence is the model&apos;s probability for the answer it gave ({calibration.definition}). The tick marks the middle
        of each band. A model probability, not a clinical certainty.
      </p>
    </div>
  );
}

function BulletList({ items }: { items: string[] }) {
  return (
    <ul className="flex max-w-[68ch] flex-col gap-2 text-body text-ink-2">
      {items.map((item) => (
        <li key={item} className="grid grid-cols-[0.75rem_1fr] gap-2">
          <span aria-hidden="true" className="mt-[0.6rem] size-1.5 rounded-full bg-ink-3" />
          <span>{item}</span>
        </li>
      ))}
    </ul>
  );
}

export function ModelCardView({ id }: { id: string }) {
  const { cards, state } = useCards();
  const card = cards?.find((c) => c.id === id);

  return (
    <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-8 px-4 py-8 md:px-6">
      <Link href="/models" className="w-fit text-ui font-semibold text-ink-2 underline-offset-2 hover:text-ink hover:underline">
        All models
      </Link>
      <MockCardNotice />
      {state}
      {cards && !card ? (
        <Notice tone="danger" title="No model with this id">
          The API does not list a model called “{id}”.
        </Notice>
      ) : null}
      {card ? (
        <>
          <header className="flex flex-col gap-3">
            <div className="flex flex-wrap items-center gap-3">
              <h1 className="font-serif text-display text-ink">{card.name}</h1>
              <StatusChip status={card.status} />
            </div>
            <p className="max-w-[68ch] text-body text-ink-2">{card.summary}</p>
            <p className="text-ui text-ink-2">
              Encoders: <span className="font-semibold text-ink">{card.encoders.join(", ")}</span>
            </p>
          </header>

          <section aria-labelledby="arch-title" className="flex flex-col gap-4">
            <h2 id="arch-title" className="font-serif text-h2 text-ink">Architecture</h2>
            <div className="rounded-[20px] bg-[radial-gradient(120%_100%_at_50%_0%,var(--surface)_0%,var(--surface-2)_60%,var(--sunken)_100%)] p-5 shadow-[inset_0_0_0_1px_var(--rule)]">
              <ArchitectureDiagram encoders={card.encoders} />
            </div>
            <ol className="grid gap-x-8 gap-y-3 md:grid-cols-2">
              {card.architecture.map((step, index) => (
                <li key={step.step} className="grid grid-cols-[1.5rem_1fr] gap-2 text-ui">
                  <span className="tabular font-bold text-ink-3">{index + 1}</span>
                  <span>
                    <span className="block font-semibold text-ink">{step.step}</span>
                    <span className="text-ink-2">{step.detail}</span>
                  </span>
                </li>
              ))}
            </ol>
          </section>

          <section aria-labelledby="eval-title" className="flex flex-col gap-4">
            <div className="flex flex-wrap items-center gap-3">
              <h2 id="eval-title" className="font-serif text-h2 text-ink">Evaluation</h2>
              <ProvenanceChip splits={card.evaluation.splits} />
            </div>
            <p className="max-w-[68ch] text-body text-ink-2">{card.evaluation.protocol}</p>
            <EvaluationSourceNotice card={card} />
            <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
              <div className="card px-5 py-2">
                <Summary card={card} />
              </div>
              <div className="card p-5">
                <h3 className="mb-3 text-ui font-semibold text-ink">Per-class recall</h3>
                <RecallChart recall={card.evaluation.per_class_recall} />
              </div>
            </div>
            <CalibrationTable card={card} />
            {card.evaluation.notes.length > 0 ? (
              <div className="flex flex-col gap-2">
                <h3 className="text-body font-semibold text-ink">Notes</h3>
                <BulletList items={card.evaluation.notes} />
              </div>
            ) : null}
          </section>

          <section aria-labelledby="limits-title" className="flex flex-col gap-3">
            <h2 id="limits-title" className="font-serif text-h2 text-ink">Limitations</h2>
            <BulletList items={card.limitations} />
          </section>
        </>
      ) : null}
    </div>
  );
}

function ComparisonTable({ cards }: { cards: ModelCard[] }) {
  const rows: { label: string; value: (c: ModelCard) => string; group?: boolean }[] = [
    { label: "Five-category accuracy", value: (c) => formatRate(c.evaluation.five_category_accuracy) },
    { label: "SD over splits", value: (c) => formatSd(c.evaluation.sd_five_category, c.evaluation.five_category_accuracy) },
    { label: "Binary accuracy", value: (c) => formatRate(c.evaluation.binary_accuracy) },
    { label: "Macro F1", value: (c) => formatF1(c.evaluation.macro_f1) },
    ...FINAL_LABELS.map((label) => ({
      label: `Recall, ${SHORT_NAMES[label].toLowerCase()}`,
      value: (c: ModelCard) => formatRate(c.evaluation.per_class_recall[label]),
      group: label === "benign",
    })),
  ];
  return (
    <div className="card overflow-x-auto">
      <table className="w-full min-w-[560px] border-collapse text-ui">
        <caption className="sr-only">Model comparison, test, mean of patient splits</caption>
        <thead>
          <tr className="bg-surface-2 text-left">
            <th scope="col" className="px-4 py-2.5 text-cap font-semibold text-ink-2">
              Test, mean of {cards[0]?.evaluation.splits ?? "N"} patient splits
            </th>
            {cards.map((card) => (
              <th key={card.id} scope="col" className="px-4 py-2.5 text-right">
                <Link href={`/models/${card.id}`} className="font-semibold text-ink underline-offset-2 hover:underline">
                  {card.name}
                </Link>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label} className={clsx("border-t", row.group ? "border-rule-strong" : "border-rule")}>
              <th scope="row" className="px-4 py-2 text-left font-medium text-ink-2">
                {row.label}
              </th>
              {cards.map((card) => (
                <td key={card.id} className="tabular px-4 py-2 text-right font-semibold text-ink">
                  {row.value(card)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ModelsIndex() {
  const { cards, state } = useCards();
  return (
    <div className="mx-auto flex w-full max-w-[1200px] flex-col gap-8 px-4 py-8 md:px-6">
      <header className="max-w-[68ch]">
        <h1 className="font-serif text-display text-ink">Models</h1>
        <p className="mt-2 text-body text-ink-2">
          Two architectures answer the same two questions from one photo. The figures below are copied from each
          model&apos;s card as the API reports them: test photos, mean over patient splits. Validation and training scores
          are not shown as performance.
        </p>
      </header>
      <MockCardNotice />
      {state}
      {cards ? (
        <>
          <ul className="grid gap-5 md:grid-cols-2">
            {cards.map((card, index) => (
              <li key={card.id} className="enter" style={{ animationDelay: `${index * 80}ms` }}>
                <Tilt max={5} className="h-full">
                  <Link
                    href={`/models/${card.id}`}
                    className="group flex h-full flex-col gap-4 rounded-[20px] bg-surface p-6 shadow-e1 transition-shadow duration-300 hover:shadow-e2"
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div>
                        <h2 className="font-serif text-h2 text-ink">{card.name}</h2>
                        <p className="mt-1 text-cap text-ink-3">Encoders: {card.encoders.join(" and ")}</p>
                      </div>
                      <StatusChip status={card.status} />
                    </div>
                    <p className="text-ui text-ink-2">{card.summary}</p>
                    <dl className="mt-auto grid grid-cols-2 gap-3">
                      {[
                        ["Five-category", card.evaluation.five_category_accuracy],
                        ["Binary", card.evaluation.binary_accuracy],
                      ].map(([label, value]) => (
                        <div key={label as string} className="rounded-[14px] bg-surface-2 px-4 py-3 shadow-[inset_0_0_0_1px_var(--rule)]">
                          <dt className="text-cap font-semibold text-ink-3">{label as string}</dt>
                          <dd className="tabular mt-1 font-serif text-[34px] leading-none text-ink">
                            <AnimatedNumber value={value as number} format={formatRate} />
                          </dd>
                        </div>
                      ))}
                    </dl>
                    <p className="flex items-center justify-between text-cap text-ink-3">
                      Test, mean of {card.evaluation.splits} patient splits
                      <span className="flex items-center gap-1 font-semibold text-accent">
                        Open the card
                        <ArrowUpRight aria-hidden="true" size={15} className="transition-transform duration-200 group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
                      </span>
                    </p>
                  </Link>
                </Tilt>
              </li>
            ))}
          </ul>
          <section aria-labelledby="compare-title" className="flex flex-col gap-3">
            <h2 id="compare-title" className="font-serif text-h2 text-ink">Side by side</h2>
            <ComparisonTable cards={cards} />
          </section>
        </>
      ) : null}
    </div>
  );
}
