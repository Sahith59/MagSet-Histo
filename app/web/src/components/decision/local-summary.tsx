"use client";

import { Printer } from "lucide-react";
import { Button } from "@/components/ui/button";
import { LabelTag, MockTag } from "@/components/ui/misc";
import type { ModelCard } from "@/lib/api";
import { formatDateTime, formatProb, shortId } from "@/lib/format";
import type { HistoryEntry } from "@/lib/history";
import { SHORT_NAMES, methodName } from "@/lib/labels";
import { confidenceBand } from "@/lib/decision";
import { ClassContextNote } from "./class-context-note";

interface LocalSummaryProps {
  entry: HistoryEntry;
  card: ModelCard | undefined;
  onPrint: () => void;
}

/** The numbers History keeps in this browser, shown when the full result is no longer on the server. */
export function LocalSummary({ entry, card, onPrint }: LocalSummaryProps) {
  const rows: [string, string][] = [
    [
      "Step 1",
      `P(malignant) ${formatProb(entry.pMalignant)}, threshold ${formatProb(entry.threshold)}: ${entry.step1Label}`,
    ],
    [
      "Step 2",
      `${entry.step2Applied ? "Applied" : "Not applied"}; top ${SHORT_NAMES[entry.topSubtype].toLowerCase()} ${formatProb(entry.topSubtypeP)}`,
    ],
    ...(entry.confidence !== null && entry.confidence !== undefined
      ? ([["Confidence", `${Math.round(entry.confidence * 100)}% (${confidenceBand(entry.confidence).toLowerCase()})`]] as [string, string][])
      : []),
    ["Model", card?.name ?? entry.modelName],
    ["Heatmap", methodName(entry.method)],
    ["Analyzed", formatDateTime(entry.createdAt)],
    ["Result", shortId(entry.id)],
  ];
  return (
    <section aria-label="Local summary" data-testid="local-summary" className="flex flex-col">
      <header className="flex items-center justify-between gap-2 border-b border-rule px-5 py-3.5">
        <h2 className="truncate text-body font-semibold" title={entry.filename}>
          {entry.filename}
        </h2>
        <span className="flex shrink-0 items-center gap-1.5">
          {entry.source === "mock" ? <MockTag /> : null}
          <span className="rounded-full bg-sunken px-2.5 py-0.5 text-cap font-semibold text-ink-2 shadow-track">
            Local summary
          </span>
        </span>
      </header>
      <div className="px-5 py-5">
        <div className="flex items-center gap-2">
          <LabelTag label={entry.finalLabel} short size="md" />
          <span className="text-cap text-ink-3">Five-category answer</span>
        </div>
        <p className="mt-2 font-serif text-[44px] leading-[1.02] tracking-[-0.01em] text-ink">{entry.finalDisplay}</p>
        <ClassContextNote card={card} label={entry.finalLabel} />
      </div>
      <dl className="tabular grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 border-t border-rule px-5 py-3.5 text-ui">
        {rows.map(([term, value]) => (
          <div key={term} className="contents">
            <dt className="text-ink-3">{term}</dt>
            <dd className="text-ink">{value}</dd>
          </div>
        ))}
      </dl>
      <footer className="flex flex-wrap items-center gap-2 border-t border-rule bg-surface-2 px-5 py-3.5">
        <Button icon={<Printer size={16} />} onClick={onPrint}>
          Print report
        </Button>
        <p className="w-full pt-1 text-cap font-semibold text-ink-2">Research use only. Not for clinical diagnosis.</p>
      </footer>
    </section>
  );
}
