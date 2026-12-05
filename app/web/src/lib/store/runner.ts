import { describeError, getApi, type WorkbenchApi } from "@/lib/api";
import { makeThumbnail } from "@/lib/browser";
import { summarizeResult } from "@/lib/history";
import { useApiStatus } from "./api-status";
import { selectedItem, useWorkspace, type QueueItem, type RunSettings } from "./workspace";

let currentController: AbortController | null = null;

function followRunningItem(itemId: string): void {
  const state = useWorkspace.getState();
  const viewing = selectedItem(state);
  const viewingFinishedResult =
    state.selection?.kind === "result" || (viewing !== null && viewing.status === "done");
  if (!viewingFinishedResult) state.select({ kind: "item", id: itemId });
}

function modelName(modelId: string): string {
  return useApiStatus.getState().models?.find((m) => m.id === modelId)?.name ?? modelId;
}

async function analyzeOne(item: QueueItem, api: WorkbenchApi, fallback: RunSettings): Promise<void> {
  const controller = new AbortController();
  currentController = controller;
  const store = useWorkspace.getState();
  store.updateItem(item.id, { status: "running", startedAt: Date.now(), finishedAt: null, error: null });
  followRunningItem(item.id);

  try {
    const result = await api.predict(item.file, item.settings ?? fallback, controller.signal);
    store.putResult(result);
    store.updateItem(item.id, { status: "done", finishedAt: Date.now(), resultId: result.id });
    const thumb = await makeThumbnail(result.image.preview);
    store.addHistory(summarizeResult(result, { source: api.mode, modelName: modelName(result.model_id), thumb }));
  } catch (error) {
    const described = describeError(error);
    store.updateItem(item.id, {
      status: described.code === "aborted" ? "stopped" : "error",
      finishedAt: Date.now(),
      error: described,
    });
  } finally {
    currentController = null;
  }
}

/** Sends queued photos one at a time, in order. Each photo is its own POST /api/predict. */
export async function runQueue(): Promise<void> {
  const initial = useWorkspace.getState();
  if (initial.running) return;

  const { mode } = useApiStatus.getState();
  const api = getApi(mode);
  const settings = initial.settings;
  initial.items
    .filter((i) => i.status === "queued")
    .forEach((i) => initial.updateItem(i.id, { settings, mode }));
  initial.setRunning(true);

  try {
    for (;;) {
      const state = useWorkspace.getState();
      if (state.stopRequested) break;
      const next = state.items.find((i) => i.status === "queued");
      if (!next) break;
      await analyzeOne(next, api, settings);
    }
  } finally {
    useWorkspace.getState().setRunning(false);
  }
}

export function stopAfterCurrent(): void {
  useWorkspace.getState().requestStop();
}

export function cancelCurrent(): void {
  useWorkspace.getState().requestStop();
  currentController?.abort();
}

export function requeue(itemId: string): void {
  useWorkspace.getState().updateItem(itemId, { status: "queued", error: null, finishedAt: null, startedAt: null });
}
