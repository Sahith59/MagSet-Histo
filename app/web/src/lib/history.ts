import type { ApiMode, PredictResult } from "@/lib/api";
import { SUBTYPES, topSubtype, type FinalLabel, type Subtype } from "@/lib/labels";

export interface HistoryEntry {
  id: string;
  filename: string;
  createdAt: string;
  source: ApiMode;
  modelId: string;
  modelName: string;
  method: string | null;
  step1Label: "benign" | "malignant";
  pMalignant: number;
  threshold: number;
  step2Applied: boolean;
  probabilities: Record<Subtype, number>;
  topSubtype: Subtype;
  topSubtypeP: number;
  finalLabel: FinalLabel;
  finalDisplay: string;
  /** Probability of the answer given (CONTRACT `final.confidence`); null for results saved before it existed. */
  confidence: number | null;
  totalMs: number;
  warnings: string[];
  width: number;
  height: number;
  thumb: string | null;
}

export function summarizeResult(
  result: PredictResult,
  meta: { source: ApiMode; modelName: string; thumb: string | null },
): HistoryEntry {
  const top = topSubtype(result.step2.probabilities);
  return {
    id: result.id,
    filename: result.filename,
    createdAt: result.created_at,
    source: meta.source,
    modelId: result.model_id,
    modelName: meta.modelName,
    method: result.heatmaps[0]?.method ?? null,
    step1Label: result.step1.label,
    pMalignant: result.step1.p_malignant,
    threshold: result.step1.threshold,
    step2Applied: result.step2.applied,
    probabilities: result.step2.probabilities,
    topSubtype: top.label,
    topSubtypeP: top.p,
    finalLabel: result.final.label,
    finalDisplay: result.final.display,
    confidence: result.final.confidence ?? null,
    totalMs: result.timing_ms.total,
    warnings: result.warnings,
    width: result.image.width,
    height: result.image.height,
    thumb: meta.thumb,
  };
}

export type SortKey = "filename" | "finalLabel" | "confidence" | "pMalignant" | "topSubtypeP" | "modelName" | "createdAt";
export type SortDirection = "ascending" | "descending";

export interface HistoryFilter {
  query: string;
  label: FinalLabel | "all";
  modelId: string | "all";
}

export const EMPTY_FILTER: HistoryFilter = { query: "", label: "all", modelId: "all" };

export function filterHistory(entries: readonly HistoryEntry[], filter: HistoryFilter): HistoryEntry[] {
  const query = filter.query.trim().toLowerCase();
  return entries.filter(
    (entry) =>
      (filter.label === "all" || entry.finalLabel === filter.label) &&
      (filter.modelId === "all" || entry.modelId === filter.modelId) &&
      (query === "" || entry.filename.toLowerCase().includes(query)),
  );
}

export function sortHistory(
  entries: readonly HistoryEntry[],
  key: SortKey,
  direction: SortDirection,
): HistoryEntry[] {
  const factor = direction === "ascending" ? 1 : -1;
  return [...entries].sort((a, b) => {
    const left = a[key] ?? null;
    const right = b[key] ?? null;
    if (left === null || right === null) return left === right ? 0 : left === null ? 1 : -1;
    const order =
      typeof left === "number" && typeof right === "number"
        ? left - right
        : String(left).localeCompare(String(right), undefined, { numeric: true });
    return order * factor;
  });
}

const CSV_COLUMNS = [
  "result_id",
  "filename",
  "analyzed_at",
  "source",
  "model_id",
  "model_name",
  "method",
  "step1_label",
  "p_malignant",
  "threshold",
  "step2_applied",
  ...SUBTYPES.map((s) => `p_${s}_given_malignant`),
  "top_subtype",
  "final_label",
  "final_display",
  "confidence",
  "total_ms",
  "warnings",
] as const;

function csvCell(value: string | number | boolean | null): string {
  const text = value === null ? "" : String(value);
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export function toCsv(entries: readonly HistoryEntry[]): string {
  const rows = entries.map((e) =>
    [
      e.id,
      e.filename,
      e.createdAt,
      e.source,
      e.modelId,
      e.modelName,
      e.method,
      e.step1Label,
      e.pMalignant,
      e.threshold,
      e.step2Applied,
      ...SUBTYPES.map((s) => e.probabilities[s]),
      e.topSubtype,
      e.finalLabel,
      e.finalDisplay,
      e.confidence ?? null,
      e.totalMs,
      e.warnings.join(" | "),
    ]
      .map(csvCell)
      .join(","),
  );
  return [CSV_COLUMNS.join(","), ...rows].join("\r\n") + "\r\n";
}

export const RESEARCH_NOTICE = "Research use only. Not for clinical diagnosis.";

export function toJson(entries: readonly HistoryEntry[], exportedAt: string): string {
  const results = entries.map((entry) => {
    const { thumb, ...rest } = entry;
    void thumb;
    return rest;
  });
  return JSON.stringify(
    { app: "breakhis-workbench", exported_at: exportedAt, notice: RESEARCH_NOTICE, results },
    null,
    2,
  );
}
