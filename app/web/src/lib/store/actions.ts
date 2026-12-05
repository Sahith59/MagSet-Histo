import { create } from "zustand";
import { ApiError, describeError, getApi, type ApiMode, type ModelCard, type PredictResult } from "@/lib/api";
import { compositeOverlay } from "@/lib/browser";
import { hasOverlayImage, heatmapImageData, toGrid, viewRegion } from "@/lib/heatmap";
import { summarizeResult, type HistoryEntry } from "@/lib/history";
import { STEP1_TARGETS } from "@/lib/labels";
import { useApiStatus } from "./api-status";
import { useWorkspace, type Recovery } from "./workspace";

export interface PrintJob {
  entry: HistoryEntry;
  result: PredictResult | null;
  card: ModelCard | undefined;
  overlay: string | null;
  overlayTarget: string | null;
}

interface PrintState {
  job: PrintJob | null;
  setJob: (job: PrintJob | null) => void;
}

export const usePrint = create<PrintState>()((set) => ({
  job: null,
  setJob: (job) => set({ job }),
}));

export type Recovered = { result: PredictResult } | { result: null; error: unknown };

/** Returns the full result from memory, or asks the API (results live there for 30 minutes). */
export async function fetchResult(id: string, source: ApiMode): Promise<Recovered> {
  const cached = useWorkspace.getState().results[id];
  if (cached) return { result: cached };
  try {
    const result = await getApi(source).result(id);
    useWorkspace.getState().putResult(result);
    return { result };
  } catch (error) {
    return { result: null, error };
  }
}

export async function recoverResult(id: string, source: ApiMode): Promise<PredictResult | null> {
  return (await fetchResult(id, source)).result;
}

export function recoveryFailure(id: string, error: unknown): Recovery {
  if (error instanceof ApiError && error.code === "not_found") return { id, state: "expired" };
  const described = describeError(error);
  return { id, state: "failed", title: described.title, detail: described.detail };
}

export async function openHistoryEntry(entry: HistoryEntry): Promise<void> {
  const store = useWorkspace.getState();
  store.select({ kind: "result", id: entry.id });
  if (store.results[entry.id]) {
    store.setRecovery(null);
    return;
  }
  store.setRecovery({ id: entry.id, state: "loading" });
  const recovered = await fetchResult(entry.id, entry.source);
  const current = useWorkspace.getState();
  if (current.recovery?.id !== entry.id) return;
  current.setRecovery(recovered.result ? null : recoveryFailure(entry.id, recovered.error));
}

function renderOverlayCanvas(raw: number[][], width: number, height: number): HTMLCanvasElement | null {
  const grid = toGrid(raw);
  if (!grid) return null;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d")?.putImageData(heatmapImageData(grid, width, height), 0, 0);
  return canvas;
}

async function overlayForPrint(result: PredictResult): Promise<{ src: string | null; target: string | null }> {
  const { viewer } = useWorkspace.getState();
  const wanted = viewer.map === "subtype" ? result.heatmaps.find((h) => !STEP1_TARGETS.includes(h.target)) : undefined;
  const map = wanted ?? result.heatmaps.find((h) => STEP1_TARGETS.includes(h.target)) ?? result.heatmaps[0];
  if (!map) return { src: null, target: null };
  const width = Math.min(1024, result.image.width);
  const layer = hasOverlayImage(map.overlay)
    ? map.overlay
    : renderOverlayCanvas(map.raw, width, Math.round(width * (result.image.height / result.image.width)));
  if (!layer) return { src: null, target: map.target };
  return { src: await compositeOverlay(result.image.preview, layer, viewer.opacity, viewRegion(map)), target: map.target };
}

export async function printReport(target: { id: string; source: ApiMode }): Promise<void> {
  const { history } = useWorkspace.getState();
  const models = useApiStatus.getState().models ?? [];
  const result = await recoverResult(target.id, target.source);
  const known = history.find((h) => h.id === target.id);
  const entry =
    known ??
    (result
      ? summarizeResult(result, {
          source: target.source,
          modelName: models.find((m) => m.id === result.model_id)?.name ?? result.model_id,
          thumb: null,
        })
      : null);
  if (!entry) return;
  const overlay = result ? await overlayForPrint(result) : { src: null, target: null };
  usePrint.getState().setJob({
    entry,
    result,
    card: models.find((m) => m.id === entry.modelId),
    overlay: overlay.src,
    overlayTarget: overlay.target,
  });
}
