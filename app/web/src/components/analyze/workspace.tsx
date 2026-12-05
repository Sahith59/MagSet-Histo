"use client";

import clsx from "clsx";
import { AnimatePresence, motion } from "framer-motion";
import Link from "next/link";
import { Check, RotateCcw, Trash2 } from "lucide-react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Notice, ResearchNotice, Spinner } from "@/components/ui/misc";
import { DecisionPanel } from "@/components/decision/decision-panel";
import { LocalSummary } from "@/components/decision/local-summary";
import { formatBytes } from "@/lib/format";
import { DURATION, EASE_OUT } from "@/lib/motion";
import { openHistoryEntry, printReport } from "@/lib/store/actions";
import { useApiStatus } from "@/lib/store/api-status";
import { requeue } from "@/lib/store/runner";
import { selectedItem, selectedResultId, useWorkspace, type QueueItem } from "@/lib/store/workspace";
import { DropZone, RejectedFiles } from "./drop-zone";
import { GlassSlide } from "./glass-slide";
import { QueueList } from "./queue-list";
import { ResultViewer } from "./result-viewer";
import { RunSettings } from "./run-settings";

const swap = {
  initial: { opacity: 0, y: 6 },
  animate: { opacity: 1, y: 0, transition: { duration: DURATION.normal, ease: EASE_OUT } },
  exit: { opacity: 0, transition: { duration: DURATION.instant } },
};

function PendingView({ item }: { item: QueueItem }) {
  const statusText: Record<QueueItem["status"], string> = {
    queued: "Waiting in the queue. Press Analyze to start.",
    running: "Running the model on this photo.",
    done: "Done.",
    error: item.error?.title ?? "Failed.",
    stopped: "Stopped before a result came back.",
  };
  const running = item.status === "running";
  return (
    <div className="flex flex-1 flex-col">
      <div className="flex items-center justify-between gap-3 px-5 pt-4 pb-3">
        <p className="truncate text-body font-semibold text-ink" title={item.name}>
          {item.name}
        </p>
        <span className="tabular shrink-0 text-cap text-ink-3">{formatBytes(item.size)}</span>
      </div>
      <div className="px-3 pb-3">
        <div className="stage-well relative flex aspect-[700/460] max-h-[min(68vh,720px)] min-h-[260px] items-center justify-center overflow-hidden rounded-[14px] p-6">
          {item.localUrl ? (
            <div className="relative aspect-[700/460] max-h-full w-full max-w-full">
              <GlassSlide>
                {/* eslint-disable-next-line @next/next/no-img-element -- local object URL preview before analysis */}
                <img src={item.localUrl} alt={`Microscope photo ${item.name}`} className="size-full object-cover outline-none" />
                {running ? (
                  <motion.span
                    aria-hidden="true"
                    className="absolute inset-y-0 -left-1/3 w-1/3 bg-[linear-gradient(90deg,transparent,rgb(143_166_255/0.35),transparent)]"
                    animate={{ x: ["0%", "400%"] }}
                    transition={{ duration: 1.6, repeat: Infinity, ease: "easeInOut" }}
                  />
                ) : null}
              </GlassSlide>
            </div>
          ) : (
            <p className="max-w-[36ch] text-center text-ui text-stage-ink">
              This browser cannot preview TIFF files. The preview appears after analysis.
            </p>
          )}
          <p
            role="status"
            className="absolute bottom-4 left-4 flex items-center gap-2 rounded-full bg-[rgb(10_13_20/0.72)] px-3 py-1.5 text-ui text-white shadow-[0_0_0_1px_rgb(255_255_255/0.12)] backdrop-blur-md"
          >
            {running ? <Spinner /> : null}
            {statusText[item.status]}
          </p>
        </div>
      </div>
    </div>
  );
}

function ItemProblem({ item }: { item: QueueItem }) {
  const removeItem = useWorkspace((s) => s.removeItem);
  const running = useWorkspace((s) => s.running);
  if (!item.error) return null;
  return (
    <div className="p-4">
      <Notice
        tone={item.status === "stopped" ? "info" : "danger"}
        role="alert"
        title={item.error.title}
        actions={
          <>
            <Button size="sm" icon={<RotateCcw size={14} />} onClick={() => requeue(item.id)} disabled={running}>
              Queue again
            </Button>
            <Button size="sm" variant="ghost" icon={<Trash2 size={14} />} onClick={() => removeItem(item.id)}>
              Remove photo
            </Button>
          </>
        }
      >
        <p>{item.error.action}</p>
        {item.error.detail ? (
          <p className="mt-1 text-cap">
            Server said: {item.error.detail}
            {item.error.status ? ` (HTTP ${item.error.status})` : ""}
          </p>
        ) : null}
      </Notice>
    </div>
  );
}

function RunningSkeleton() {
  return (
    <div className="flex flex-col gap-5 p-5" aria-busy="true">
      <p className="flex items-center gap-2 text-ui text-ink-2">
        <Spinner className="text-accent" /> Step 1, step 2 and the heatmaps are computed in one request.
      </p>
      <span className="h-10 w-3/5 animate-pulse rounded-[10px] bg-sunken motion-reduce:animate-none" />
      {[0, 1, 2].map((row) => (
        <div key={row} className="flex flex-col gap-2">
          <span className="h-3 w-2/5 animate-pulse rounded-full bg-sunken motion-reduce:animate-none" />
          <span className="h-2.5 w-full animate-pulse rounded-full bg-sunken motion-reduce:animate-none" />
        </div>
      ))}
    </div>
  );
}

const PRIMER_STEPS = [
  {
    title: "Benign or malignant",
    text: "The model scores P(malignant) from 0 to 1. Below the threshold the answer is benign and the photo stops here.",
  },
  {
    title: "Malignant subtype",
    text: "Only for malignant photos: the estimate is split across ductal, lobular, mucinous and papillary.",
  },
  {
    title: "Answer",
    text: "Benign, or the subtype with the largest share, shown next to how often this model gets that class right on test patients.",
  },
] as const;

function TwoStepPrimer() {
  return (
    <div className="flex flex-col gap-5 p-5">
      <div>
        <h2 className="font-serif text-h2 text-ink">How a photo is judged</h2>
        <p className="mt-1 text-ui text-ink-2">Two questions, asked in order, about one photo at a time.</p>
      </div>
      <ol className="relative flex flex-col gap-3">
        <span aria-hidden="true" className="absolute top-5 bottom-5 left-[19px] w-0.5 rounded-full bg-[linear-gradient(var(--rule),var(--accent-wash),var(--rule))]" />
        {PRIMER_STEPS.map((step, index) => (
          <li key={step.title} className="relative grid grid-cols-[40px_1fr] gap-3">
            <span
              aria-hidden="true"
              className={clsx(
                "tabular relative flex size-10 items-center justify-center rounded-[12px] text-ui font-semibold",
                index === 2 ? "bg-accent text-on-accent shadow-accent" : "key text-ink",
              )}
            >
              {index === 2 ? <Check size={18} strokeWidth={2.5} /> : index + 1}
            </span>
            <span className="rounded-[12px] bg-surface-2 px-3.5 py-3 shadow-[inset_0_0_0_1px_var(--rule)]">
              <strong className="block text-ui font-semibold text-ink">{step.title}</strong>
              <span className="mt-0.5 block text-cap text-ink-2">{step.text}</span>
            </span>
          </li>
        ))}
      </ol>
      <p className="text-ui text-ink-2">
        Every number on a result is explained where it appears.{" "}
        <Link href="/method" className="font-semibold text-accent underline-offset-2 hover:underline">
          Read the method
        </Link>
      </p>
      <ResearchNotice className="border-t border-rule pt-4" />
    </div>
  );
}

function RecoveryNotice() {
  const recovery = useWorkspace((s) => s.recovery);
  if (!recovery) return null;
  if (recovery.state === "loading") {
    return (
      <p role="status" className="flex items-center gap-2 p-5 text-ui text-ink-2">
        <Spinner className="text-accent" /> Fetching the full result from the API.
      </p>
    );
  }
  if (recovery.state === "expired") {
    return (
      <div className="p-5" data-testid="recovery-expired">
        <Notice tone="info" title="Result expired on the server">
          The API keeps each result for 30 minutes and forgets it when it restarts, so this photo and its heatmaps are
          gone. The local summary from History is still shown, and its report prints without the photo. Analyze the photo
          again for the full result.
        </Notice>
      </div>
    );
  }
  return <RecoveryFailed id={recovery.id} title={recovery.title} detail={recovery.detail} />;
}

function RecoveryFailed({ id, title, detail }: { id: string; title: string; detail: string | null }) {
  const entry = useWorkspace((s) => s.history.find((h) => h.id === id));
  return (
    <div className="flex flex-col items-start gap-3 p-5" data-testid="recovery-failed">
      <Notice tone="caution" title={`Could not fetch the full result: ${title}`}>
        {detail ? `${detail} ` : ""}The local summary from History is still shown.
      </Notice>
      {entry ? (
        <Button icon={<RotateCcw size={16} />} onClick={() => void openHistoryEntry(entry)}>
          Try again
        </Button>
      ) : null}
    </div>
  );
}

export function AnalyzeWorkspace() {
  const items = useWorkspace((s) => s.items);
  const selection = useWorkspace((s) => s.selection);
  const results = useWorkspace((s) => s.results);
  const history = useWorkspace((s) => s.history);
  const mode = useApiStatus((s) => s.mode);
  const models = useApiStatus((s) => s.models);
  const recovery = useWorkspace((s) => s.recovery);

  const item = selectedItem({ items, selection });
  const resultId = selectedResultId({ items, selection });
  const result = resultId ? results[resultId] : undefined;
  const entry = resultId ? history.find((h) => h.id === resultId) : undefined;
  const source = item?.mode ?? entry?.source ?? mode;
  const card = result ? models?.find((m) => m.id === result.model_id) : undefined;
  const empty = items.length === 0 && !result;

  let center: ReactNode;
  let centerKey: string;
  if (result) {
    center = <ResultViewer key={result.id} result={result} card={card} />;
    centerKey = `result-${result.id}`;
  } else if (item) {
    center = <PendingView item={item} />;
    centerKey = `item-${item.id}`;
  } else if (selection?.kind === "result") {
    center = <RecoveryNotice />;
    centerKey = "recovery";
  } else {
    center = <p className="p-6 text-ui text-ink-2">Select a photo in the list to see it here.</p>;
    centerKey = "idle";
  }

  let side: ReactNode = <TwoStepPrimer />;
  let sideKey = "primer";
  if (result) {
    side = (
      <DecisionPanel
        key={result.id}
        result={result}
        card={card}
        source={source}
        onPrint={() => void printReport({ id: result.id, source })}
      />
    );
    sideKey = `result-${result.id}`;
  } else if (entry && selection?.kind === "result" && recovery?.state !== "loading") {
    side = (
      <LocalSummary
        key={entry.id}
        entry={entry}
        card={models?.find((m) => m.id === entry.modelId)}
        onPrint={() => void printReport({ id: entry.id, source: entry.source })}
      />
    );
    sideKey = `local-${entry.id}`;
  } else if (item?.status === "running") {
    side = <RunningSkeleton />;
    sideKey = `running-${item.id}`;
  } else if (item?.error) {
    side = <ItemProblem item={item} />;
    sideKey = `problem-${item.id}`;
  }

  return (
    <div
      className={clsx(
        "mx-auto grid w-full max-w-[1680px] flex-1 items-start gap-5 px-4 py-6 md:px-8",
        "lg:grid-cols-[300px_minmax(0,1fr)] xl:grid-cols-[300px_minmax(0,1fr)_380px]",
      )}
    >
      <h1 className="sr-only">Analyze microscope photos</h1>
      <div className={clsx("flex flex-col gap-4 md:grid md:items-start lg:flex lg:flex-col", empty ? "md:grid-cols-1" : "md:grid-cols-2")}>
        {!empty ? <QueueList /> : null}
        <div className="flex flex-col gap-4">
          <RejectedFiles />
          <RunSettings />
        </div>
      </div>
      {empty ? (
        <div className="enter flex min-w-0 flex-col">
          <DropZone size="hero" />
        </div>
      ) : (
        <section aria-label="Viewer" className="card min-w-0 overflow-hidden xl:sticky xl:top-[84px]">
          <AnimatePresence mode="wait" initial={false}>
            <motion.div key={centerKey} {...swap} className="flex flex-col">
              {center}
            </motion.div>
          </AnimatePresence>
        </section>
      )}
      <aside aria-label="Decision" className="card min-w-0 overflow-hidden lg:col-span-2 xl:col-span-1">
        <AnimatePresence mode="wait" initial={false}>
          <motion.div key={sideKey} {...swap}>
            {side}
          </motion.div>
        </AnimatePresence>
      </aside>
    </div>
  );
}
