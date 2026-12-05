"use client";

import { AnimatePresence, LayoutGroup, motion } from "framer-motion";
import { AlertTriangle, Clock, CircleSlash, Play, X } from "lucide-react";
import { useEffect, useState } from "react";
import { Button, IconButton } from "@/components/ui/button";
import { LabelTag, Spinner } from "@/components/ui/misc";
import { formatProb, formatSeconds } from "@/lib/format";
import { SPRING } from "@/lib/motion";
import { DropZone } from "./drop-zone";
import { cancelCurrent, runQueue, stopAfterCurrent } from "@/lib/store/runner";
import { useApiStatus, modelStatus } from "@/lib/store/api-status";
import { useWorkspace, type QueueItem } from "@/lib/store/workspace";

function useElapsed(startedAt: number | null, active: boolean): number {
  const [now, setNow] = useState(0);
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(id);
  }, [active]);
  return startedAt && now ? Math.max(0, now - startedAt) : 0;
}

function Thumb({ item }: { item: QueueItem }) {
  const result = useWorkspace((s) => (item.resultId ? s.results[item.resultId] : undefined));
  const src = result?.image.preview ?? item.localUrl;
  if (!src) {
    return (
      <span className="flex size-11 items-center justify-center rounded-[8px] bg-sunken text-[10px] font-bold text-ink-3 shadow-track">
        {item.name.split(".").pop()?.toUpperCase().slice(0, 4)}
      </span>
    );
  }
  return (
    // eslint-disable-next-line @next/next/no-img-element -- local object URL or API data URL
    <img
      src={src}
      alt=""
      className="size-11 rounded-[8px] object-cover shadow-[0_1px_2px_rgb(21_27_43/0.2),0_0_0_1px_rgb(21_27_43/0.08)]"
    />
  );
}

function ItemStatusLine({ item }: { item: QueueItem }) {
  const result = useWorkspace((s) => (item.resultId ? s.results[item.resultId] : undefined));
  const elapsed = useElapsed(item.startedAt, item.status === "running");
  switch (item.status) {
    case "queued":
      return (
        <span className="flex items-center gap-1.5 text-ink-3">
          <Clock aria-hidden="true" size={13} /> Queued
        </span>
      );
    case "running":
      return (
        <span className="tabular flex items-center gap-1.5 text-ink">
          <Spinner /> Analyzing, {formatSeconds(elapsed)}
        </span>
      );
    case "done":
      return result ? (
        <span className="tabular flex items-center gap-2 text-ink-2">
          <LabelTag label={result.final.label} short />
          <span>P(m) {formatProb(result.step1.p_malignant)}</span>
        </span>
      ) : (
        <span className="text-ink-2">Done</span>
      );
    case "error":
      return (
        <span className="flex items-center gap-1.5 text-danger">
          <AlertTriangle aria-hidden="true" size={13} className="shrink-0" />
          <span className="truncate">{item.error?.title ?? "Failed"}</span>
        </span>
      );
    case "stopped":
      return (
        <span className="flex items-center gap-1.5 text-ink-3">
          <CircleSlash aria-hidden="true" size={13} /> Stopped
        </span>
      );
  }
}

function QueueRow({ item, selected }: { item: QueueItem; selected: boolean }) {
  const select = useWorkspace((s) => s.select);
  const removeItem = useWorkspace((s) => s.removeItem);
  return (
    <motion.li
      layout="position"
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, x: -12, transition: { duration: 0.15 } }}
      transition={SPRING.gentle}
      data-testid="queue-item"
      data-status={item.status}
      className="group relative flex items-center gap-1 rounded-[12px] pr-1.5"
    >
      {selected ? (
        <motion.span
          layoutId="queue-selection"
          layoutDependency={item.id}
          aria-hidden="true"
          transition={SPRING.snappy}
          className="absolute inset-0 rounded-[12px] bg-surface shadow-[var(--bevel),0_0_0_1.5px_var(--accent),0_8px_18px_-10px_rgb(37_80_224/0.5)]"
        />
      ) : (
        <span aria-hidden="true" className="absolute inset-0 rounded-[12px] transition-colors duration-150 group-hover:bg-sunken/70" />
      )}
      <button
        type="button"
        aria-current={selected ? "true" : undefined}
        onClick={() => select({ kind: "item", id: item.id })}
        className="relative grid min-w-0 flex-1 grid-cols-[44px_minmax(0,1fr)] items-center gap-3 rounded-[12px] py-2 pl-2 text-left"
      >
        <Thumb item={item} />
        <span className="min-w-0">
          <span className="block truncate text-ui font-semibold text-ink" title={item.name}>
            {item.name}
          </span>
          <span className="block text-cap">
            <ItemStatusLine item={item} />
          </span>
        </span>
      </button>
      <IconButton
        label={`Remove ${item.name}`}
        size="sm"
        disabled={item.status === "running"}
        onClick={() => removeItem(item.id)}
        className="relative opacity-60 group-hover:opacity-100 focus-visible:opacity-100"
      >
        <X size={15} />
      </IconButton>
    </motion.li>
  );
}

function RunControls() {
  const items = useWorkspace((s) => s.items);
  const running = useWorkspace((s) => s.running);
  const stopRequested = useWorkspace((s) => s.stopRequested);
  const modelId = useWorkspace((s) => s.settings.modelId);
  const status = useApiStatus((s) => (s.mode === "live" && s.connection !== "online" ? s.connection : "online"));
  const model = useApiStatus((s) => modelStatus(s, modelId).status);

  const queued = items.filter((i) => i.status === "queued").length;
  const position = items.filter((i) => i.status !== "queued").length;
  const blocked =
    status === "offline" ? "The API is offline." : model !== "ready" ? "The selected model is not ready." : null;

  if (running) {
    return (
      <div className="flex flex-col gap-2">
        <div role="status" className="flex flex-col gap-1.5">
          <p className="tabular text-cap font-semibold text-ink-2">
            {stopRequested ? "Stopping after this photo" : `Analyzing photo ${position} of ${position + queued}`}
          </p>
          <span aria-hidden="true" className="h-1.5 overflow-hidden rounded-full bg-sunken shadow-track">
            <motion.span
              className="block h-full origin-left rounded-full bg-accent"
              initial={false}
              animate={{ scaleX: Math.max(0.04, (position - 0.5) / Math.max(1, position + queued)) }}
              transition={SPRING.gentle}
            />
          </span>
        </div>
        <div className="flex gap-2">
          <Button className="flex-1" onClick={stopAfterCurrent} disabled={stopRequested}>
            Stop after this photo
          </Button>
          <Button variant="danger" onClick={cancelCurrent}>
            Cancel
          </Button>
        </div>
      </div>
    );
  }

  if (queued === 0) {
    return <p className="text-cap text-ink-3">All photos are analyzed. Add more to continue.</p>;
  }

  return (
    <div className="flex flex-col gap-1.5">
      <Button
        variant="primary"
        size="lg"
        className="w-full"
        icon={<Play size={16} fill="currentColor" />}
        disabled={blocked !== null}
        onClick={() => void runQueue()}
      >
        Analyze {queued} {queued === 1 ? "photo" : "photos"}
      </Button>
      {blocked ? <p className="text-cap text-ink-3">{blocked}</p> : null}
    </div>
  );
}

export function QueueList() {
  const items = useWorkspace((s) => s.items);
  const selection = useWorkspace((s) => s.selection);
  const clearFinished = useWorkspace((s) => s.clearFinished);
  const finished = items.some((i) => i.status !== "queued" && i.status !== "running");

  return (
    <section aria-labelledby="queue-title" className="card flex min-h-0 flex-col">
      <div className="flex items-center justify-between gap-2 px-4 pt-3.5 pb-2">
        <h2 id="queue-title" className="flex items-center gap-2 text-body font-semibold text-ink">
          Photos
          <span className="tabular rounded-full bg-sunken px-2 text-cap font-semibold text-ink-2 shadow-track">{items.length}</span>
        </h2>
        {finished ? (
          <Button variant="ghost" size="sm" onClick={clearFinished}>
            Clear finished
          </Button>
        ) : null}
      </div>
      {items.length === 0 ? (
        <p className="px-4 pb-4 text-ui text-ink-3">No photos yet. Add one or more to start.</p>
      ) : (
        <LayoutGroup id="queue">
          <ol className="flex max-h-[min(40vh,400px)] flex-col gap-1 overflow-y-auto px-2 pb-2">
            <AnimatePresence initial={false}>
              {items.map((item) => (
                <QueueRow
                  key={item.id}
                  item={item}
                  selected={selection?.kind === "item" && selection.id === item.id}
                />
              ))}
            </AnimatePresence>
          </ol>
        </LayoutGroup>
      )}
      <div className="px-3 pb-3">
        <DropZone />
      </div>
      {items.length > 0 ? (
        <div className="border-t border-rule bg-surface-2 px-4 py-3.5 rounded-b-panel">
          <RunControls />
        </div>
      ) : null}
    </section>
  );
}
