"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { Download, ImagePlus } from "lucide-react";
import { SlideMark } from "@/components/ui/misc";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { downloadText, timestampForFile } from "@/lib/browser";
import { toCsv, toJson, type HistoryEntry } from "@/lib/history";
import { openHistoryEntry, printReport } from "@/lib/store/actions";
import { useWorkspace } from "@/lib/store/workspace";
import { HistoryTable } from "./history-table";

function ExportButtons({ rows }: { rows: HistoryEntry[] }) {
  const disabled = rows.length === 0;
  const stamp = () => timestampForFile();
  return (
    <div className="flex gap-2">
      <Button
        icon={<Download size={15} />}
        disabled={disabled}
        onClick={() => downloadText(`breakhis-results-${stamp()}.csv`, toCsv(rows), "text/csv;charset=utf-8")}
      >
        Export CSV
      </Button>
      <Button
        icon={<Download size={15} />}
        disabled={disabled}
        onClick={() =>
          downloadText(`breakhis-results-${stamp()}.json`, toJson(rows, new Date().toISOString()), "application/json")
        }
      >
        Export JSON
      </Button>
    </div>
  );
}

function ClearHistory() {
  const clearHistory = useWorkspace((s) => s.clearHistory);
  const [confirming, setConfirming] = useState(false);
  if (!confirming) {
    return (
      <Button variant="danger" size="sm" onClick={() => setConfirming(true)}>
        Clear history
      </Button>
    );
  }
  return (
    <div role="group" aria-label="Confirm clearing history" className="flex items-center gap-2">
      <span className="text-ui text-ink-2">Remove every row from this browser?</span>
      <Button
        variant="danger"
        size="sm"
        className="border-danger"
        onClick={() => {
          clearHistory();
          setConfirming(false);
        }}
      >
        Clear all
      </Button>
      <Button size="sm" onClick={() => setConfirming(false)}>
        Keep
      </Button>
    </div>
  );
}

export function HistoryView() {
  const history = useWorkspace((s) => s.history);
  const removeHistory = useWorkspace((s) => s.removeHistory);
  const router = useRouter();

  return (
    <div className="enter mx-auto flex w-full max-w-[1680px] flex-col gap-6 px-4 py-10 md:px-8">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-[68ch]">
          <h1 className="font-serif text-display text-ink">History</h1>
          <p className="mt-2 text-body text-ink-2">
            Every photo analyzed in this browser. The numbers and a small thumbnail stay in local storage on this
            device; full photos and heatmaps stay in memory for this tab only. Nothing here is sent anywhere.
          </p>
        </div>
        {history.length > 0 ? <ClearHistory /> : null}
      </header>
      {history.length === 0 ? (
        <div className="card flex flex-col items-center px-6 py-16 text-center">
          <SlideMark className="size-12 drop-shadow-[0_6px_12px_rgb(37_80_224/0.35)]" />
          <p className="mt-5 font-serif text-h2 text-ink">No results yet</p>
          <p className="mx-auto mt-2 max-w-[48ch] text-body text-ink-2">
            Analyzed photos appear here with their answer, P(malignant) and top subtype, ready to sort, filter and export.
          </p>
          <Link
            href="/"
            className="mt-6 inline-flex h-11 items-center gap-2 rounded-ctl px-5 text-ui font-semibold text-on-accent shadow-accent [background:var(--accent-face)] transition-[filter,transform] duration-150 hover:brightness-105 active:translate-y-px"
          >
            <ImagePlus aria-hidden="true" size={17} />
            Analyze photos
          </Link>
        </div>
      ) : (
        <HistoryTable
          entries={history}
          onOpen={(entry) => {
            void openHistoryEntry(entry);
            router.push("/");
          }}
          onReport={(entry) => void printReport({ id: entry.id, source: entry.source })}
          onRemove={(entry) => removeHistory(entry.id)}
        >
          {(visible) => <ExportButtons rows={visible} />}
        </HistoryTable>
      )}
    </div>
  );
}
