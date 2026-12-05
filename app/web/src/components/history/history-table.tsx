"use client";

import clsx from "clsx";
import { ArrowDown, ArrowUp, ArrowUpDown, Eye, Printer, Trash2 } from "lucide-react";
import { useId, useMemo, useState, type ReactNode } from "react";
import { Button, IconButton } from "@/components/ui/button";
import { LabelTag, MockTag } from "@/components/ui/misc";
import { formatDateTime, formatProb } from "@/lib/format";
import {
  EMPTY_FILTER,
  filterHistory,
  sortHistory,
  type HistoryEntry,
  type HistoryFilter,
  type SortDirection,
  type SortKey,
} from "@/lib/history";
import { FINAL_LABELS, CLASS_NAMES, SHORT_NAMES, type FinalLabel } from "@/lib/labels";

interface HistoryTableProps {
  entries: readonly HistoryEntry[];
  onOpen: (entry: HistoryEntry) => void;
  onReport: (entry: HistoryEntry) => void;
  onRemove: (entry: HistoryEntry) => void;
  children?: (visible: HistoryEntry[]) => ReactNode;
}

const COLUMNS: { key: SortKey; label: string; numeric?: boolean }[] = [
  { key: "filename", label: "File" },
  { key: "finalLabel", label: "Answer" },
  { key: "confidence", label: "Confidence", numeric: true },
  { key: "pMalignant", label: "P(malignant)", numeric: true },
  { key: "topSubtypeP", label: "Top subtype", numeric: true },
  { key: "modelName", label: "Model" },
  { key: "createdAt", label: "Analyzed" },
];

function SortHeader({
  column,
  active,
  direction,
  onSort,
}: {
  column: (typeof COLUMNS)[number];
  active: boolean;
  direction: SortDirection;
  onSort: () => void;
}) {
  const Icon = !active ? ArrowUpDown : direction === "ascending" ? ArrowUp : ArrowDown;
  return (
    <th
      scope="col"
      aria-sort={active ? direction : "none"}
      className={clsx("px-3 py-3 font-semibold whitespace-nowrap", column.numeric ? "text-right" : "text-left")}
    >
      <button
        type="button"
        onClick={onSort}
        className={clsx(
          "inline-flex items-center gap-1 rounded-chip py-0.5 transition-colors duration-150",
          active ? "text-ink" : "text-ink-2 hover:text-ink",
          column.numeric && "flex-row-reverse",
        )}
      >
        {column.label}
        <Icon aria-hidden="true" size={13} className={active ? "text-ink" : "text-ink-3"} />
      </button>
    </th>
  );
}

function MiniRuler({ p, threshold }: { p: number; threshold: number }) {
  return (
    <span aria-hidden="true" className="track relative inline-block h-1.5 w-12 rounded-full align-middle">
      <span className="absolute -top-0.5 -bottom-0.5 w-px bg-ink-3" style={{ left: `${threshold * 100}%` }} />
      <span
        className={clsx("absolute -top-1 -bottom-1 w-0.5 -translate-x-1/2 rounded-full", p >= threshold ? "bg-malignant" : "bg-benign")}
        style={{ left: `${Math.min(1, Math.max(0, p)) * 100}%` }}
      />
    </span>
  );
}

function Filters({
  filter,
  onChange,
  models,
}: {
  filter: HistoryFilter;
  onChange: (filter: HistoryFilter) => void;
  models: { id: string; name: string }[];
}) {
  const ids = { query: useId(), label: useId(), model: useId() };
  const fieldClass =
    "h-10 rounded-[10px] bg-surface px-3 text-ui text-ink shadow-[inset_0_1px_2px_rgb(21_27_43/0.06),0_0_0_1px_var(--rule-strong)] outline-none transition-shadow duration-150 focus-visible:shadow-[0_0_0_2px_var(--accent)]";
  return (
    <div className="flex flex-wrap items-end gap-3">
      <div className="flex flex-col gap-1">
        <label htmlFor={ids.query} className="text-cap font-semibold text-ink-2">
          Search file names
        </label>
        <input
          id={ids.query}
          type="search"
          value={filter.query}
          onChange={(event) => onChange({ ...filter, query: event.target.value })}
          className={clsx(fieldClass, "w-56")}
        />
      </div>
      <div className="flex flex-col gap-1">
        <label htmlFor={ids.label} className="text-cap font-semibold text-ink-2">
          Answer
        </label>
        <select
          id={ids.label}
          value={filter.label}
          onChange={(event) => onChange({ ...filter, label: event.target.value as FinalLabel | "all" })}
          className={fieldClass}
        >
          <option value="all">All answers</option>
          {FINAL_LABELS.map((label) => (
            <option key={label} value={label}>
              {CLASS_NAMES[label]}
            </option>
          ))}
        </select>
      </div>
      <div className="flex flex-col gap-1">
        <label htmlFor={ids.model} className="text-cap font-semibold text-ink-2">
          Model
        </label>
        <select
          id={ids.model}
          value={filter.modelId}
          onChange={(event) => onChange({ ...filter, modelId: event.target.value })}
          className={fieldClass}
        >
          <option value="all">All models</option>
          {models.map((model) => (
            <option key={model.id} value={model.id}>
              {model.name}
            </option>
          ))}
        </select>
      </div>
    </div>
  );
}

function Row({ entry, onOpen, onReport, onRemove }: { entry: HistoryEntry } & Omit<HistoryTableProps, "entries" | "children">) {
  return (
    <tr data-testid="history-row" className="border-t border-rule align-middle transition-colors duration-150 hover:bg-surface-2">
      <td className="py-2.5 pr-1 pl-4">
        {entry.thumb ? (
          // eslint-disable-next-line @next/next/no-img-element -- small thumbnail stored in local storage
          <img
            src={entry.thumb}
            alt=""
            className="h-10 w-[60px] rounded-[8px] object-cover shadow-[0_1px_2px_rgb(21_27_43/0.2),0_0_0_1px_rgb(21_27_43/0.08)]"
          />
        ) : (
          <span className="block h-10 w-[60px] rounded-[8px] bg-sunken shadow-track" />
        )}
      </td>
      <td className="max-w-[18rem] px-3 py-1.5">
        <span className="block truncate font-semibold text-ink" title={entry.filename}>
          {entry.filename}
        </span>
        <span className="flex gap-2 text-cap text-ink-3">
          {entry.source === "mock" ? <MockTag /> : null}
          {entry.warnings.length > 0 ? (
            <span className="text-caution">
              {entry.warnings.length} {entry.warnings.length === 1 ? "warning" : "warnings"}
            </span>
          ) : null}
        </span>
      </td>
      <td className="px-3 py-1.5">
        <LabelTag label={entry.finalLabel} short />
      </td>
      <td className="tabular px-3 py-1.5 text-right whitespace-nowrap">
        {entry.confidence === null || entry.confidence === undefined ? (
          <span className="text-ink-3">Not recorded</span>
        ) : (
          <span className="inline-flex items-center gap-2">
            <span aria-hidden="true" className="relative inline-block h-1.5 w-10 overflow-hidden rounded-full bg-sunken shadow-track">
              <span className="absolute inset-y-0 left-0 rounded-full bg-accent" style={{ width: `${Math.round(entry.confidence * 100)}%` }} />
            </span>
            {Math.round(entry.confidence * 100)}%
          </span>
        )}
      </td>
      <td className="tabular px-3 py-1.5 text-right whitespace-nowrap">
        <span className="inline-flex items-center gap-2.5">
          <MiniRuler p={entry.pMalignant} threshold={entry.threshold} />
          {formatProb(entry.pMalignant)}
        </span>
      </td>
      <td className={clsx("tabular px-3 py-1.5 text-right whitespace-nowrap", !entry.step2Applied && "text-ink-3")}>
        {SHORT_NAMES[entry.topSubtype]} {formatProb(entry.topSubtypeP)}
        {!entry.step2Applied ? <span className="block text-cap">not applied</span> : null}
      </td>
      <td className="px-3 py-1.5 whitespace-nowrap text-ink-2">{entry.modelName}</td>
      <td className="tabular px-3 py-1.5 whitespace-nowrap text-ink-2">{formatDateTime(entry.createdAt)}</td>
      <td className="py-1.5 pr-2 pl-1">
        <span className="flex justify-end gap-0.5">
          <IconButton size="sm" label={`Open ${entry.filename}`} onClick={() => onOpen(entry)}>
            <Eye size={16} />
          </IconButton>
          <IconButton size="sm" label={`Print report for ${entry.filename}`} onClick={() => onReport(entry)}>
            <Printer size={16} />
          </IconButton>
          <IconButton size="sm" label={`Remove ${entry.filename} from history`} onClick={() => onRemove(entry)}>
            <Trash2 size={16} />
          </IconButton>
        </span>
      </td>
    </tr>
  );
}

export function HistoryTable({ entries, onOpen, onReport, onRemove, children }: HistoryTableProps) {
  const [filter, setFilter] = useState<HistoryFilter>(EMPTY_FILTER);
  const [sort, setSort] = useState<{ key: SortKey; direction: SortDirection }>({ key: "createdAt", direction: "descending" });
  const models = useMemo(
    () => [...new Map(entries.map((e) => [e.modelId, { id: e.modelId, name: e.modelName }])).values()],
    [entries],
  );
  const visible = useMemo(
    () => sortHistory(filterHistory(entries, filter), sort.key, sort.direction),
    [entries, filter, sort],
  );

  function toggleSort(key: SortKey) {
    setSort((current) =>
      current.key === key
        ? { key, direction: current.direction === "ascending" ? "descending" : "ascending" }
        : { key, direction: key === "createdAt" || key === "pMalignant" || key === "topSubtypeP" || key === "confidence" ? "descending" : "ascending" },
    );
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <Filters filter={filter} onChange={setFilter} models={models} />
        {children?.(visible)}
      </div>
      <p role="status" className="tabular text-cap text-ink-3">
        Showing {visible.length} of {entries.length} {entries.length === 1 ? "result" : "results"}
      </p>
      <div className="card overflow-x-auto">
        <table className="w-full min-w-[860px] border-collapse text-ui">
          <caption className="sr-only">Analyzed photos. Column headers sort the table.</caption>
          <thead className="bg-surface-2 text-cap">
            <tr>
              <th scope="col" className="py-3 pl-4 text-left font-semibold text-ink-2">
                Photo
              </th>
              {COLUMNS.map((column) => (
                <SortHeader
                  key={column.key}
                  column={column}
                  active={sort.key === column.key}
                  direction={sort.direction}
                  onSort={() => toggleSort(column.key)}
                />
              ))}
              <th scope="col" className="py-2 pr-3 text-right font-semibold text-ink-2">
                <span className="sr-only">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {visible.map((entry) => (
              <Row key={entry.id} entry={entry} onOpen={onOpen} onReport={onReport} onRemove={onRemove} />
            ))}
          </tbody>
        </table>
        {visible.length === 0 ? (
          <div className="flex items-center justify-between gap-3 border-t border-rule px-4 py-4">
            <p className="text-ui text-ink-2">No results match these filters.</p>
            <Button size="sm" onClick={() => setFilter(EMPTY_FILTER)}>
              Clear filters
            </Button>
          </div>
        ) : null}
      </div>
    </div>
  );
}
