import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import {
  ACCEPTED_EXTENSIONS,
  ACCEPTED_TYPES,
  ERROR_COPY,
  MAX_UPLOAD_BYTES,
  type ApiMode,
  type DescribedError,
  type PredictResult,
} from "@/lib/api";
import type { HistoryEntry } from "@/lib/history";
import type { CamMethod } from "@/lib/labels";

export type ItemStatus = "queued" | "running" | "done" | "error" | "stopped";

export interface RunSettings {
  modelId: string;
  method: CamMethod;
  explain: boolean;
}

export interface QueueItem {
  id: string;
  name: string;
  size: number;
  type: string;
  file: File;
  localUrl: string | null;
  status: ItemStatus;
  settings: RunSettings | null;
  mode: ApiMode | null;
  startedAt: number | null;
  finishedAt: number | null;
  error: DescribedError | null;
  resultId: string | null;
}

export interface RejectedFile {
  name: string;
  error: DescribedError;
}

export interface ViewerPrefs {
  map: "malignant" | "subtype";
  layout: "overlay" | "split";
  opacity: number;
}

export type Selection = { kind: "item"; id: string } | { kind: "result"; id: string } | null;

export type Recovery =
  | { id: string; state: "loading" }
  /** The API answered not_found: the result expired (30 minutes) or the server restarted. */
  | { id: string; state: "expired" }
  /** Any other failure, such as the API being offline. */
  | { id: string; state: "failed"; title: string; detail: string | null };

interface WorkspaceState {
  items: QueueItem[];
  results: Record<string, PredictResult>;
  history: HistoryEntry[];
  settings: RunSettings;
  viewer: ViewerPrefs;
  selection: Selection;
  running: boolean;
  stopRequested: boolean;
  rejected: RejectedFile[];
  recovery: Recovery | null;
  setRecovery: (recovery: Recovery | null) => void;
  addFiles: (files: File[]) => void;
  dismissRejected: () => void;
  removeItem: (id: string) => void;
  clearFinished: () => void;
  updateItem: (id: string, patch: Partial<QueueItem>) => void;
  select: (selection: Selection) => void;
  putResult: (result: PredictResult) => void;
  addHistory: (entry: HistoryEntry) => void;
  removeHistory: (id: string) => void;
  clearHistory: () => void;
  setSettings: (patch: Partial<RunSettings>) => void;
  setViewer: (patch: Partial<ViewerPrefs>) => void;
  setRunning: (running: boolean) => void;
  requestStop: () => void;
}

const MAX_HISTORY = 500;

const serverStorage: Storage = {
  length: 0,
  clear: () => undefined,
  getItem: () => null,
  key: () => null,
  removeItem: () => undefined,
  setItem: () => undefined,
};
const BROWSER_PREVIEWABLE = new Set(["image/png", "image/jpeg"]);

function newId(): string {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `item-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function describeClientRejection(file: File): DescribedError | null {
  const name = file.name.toLowerCase();
  const typeOk =
    (ACCEPTED_TYPES as readonly string[]).includes(file.type) ||
    ACCEPTED_EXTENSIONS.some((extension) => name.endsWith(extension));
  if (!typeOk) {
    return { code: "unsupported_media", ...ERROR_COPY.unsupported_media, detail: file.type || "Unknown type", status: null };
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return { code: "too_large", ...ERROR_COPY.too_large, detail: `${(file.size / 1048576).toFixed(1)} MB`, status: null };
  }
  if (file.size === 0) {
    return { code: "invalid_image", ...ERROR_COPY.invalid_image, detail: "The file is empty.", status: null };
  }
  return null;
}

function toQueueItem(file: File): QueueItem {
  return {
    id: newId(),
    name: file.name,
    size: file.size,
    type: file.type,
    file,
    localUrl: BROWSER_PREVIEWABLE.has(file.type) ? URL.createObjectURL(file) : null,
    status: "queued",
    settings: null,
    mode: null,
    startedAt: null,
    finishedAt: null,
    error: null,
    resultId: null,
  };
}

function revoke(item: QueueItem): void {
  if (item.localUrl) URL.revokeObjectURL(item.localUrl);
}

export const DEFAULT_SETTINGS: RunSettings = { modelId: "uni2h-conch", method: "gradcam", explain: true };
export const DEFAULT_VIEWER: ViewerPrefs = {
  map: "malignant",
  layout: "overlay",
  opacity: 0.5,
};
// Version 1 switched the overlay to an opaque jet map, so a remembered opacity no longer means the same blend.
// Version 2 retired the UNI2-h-only model, so a remembered choice of it falls back to the default.
const PERSIST_VERSION = 2;
const RETIRED_MODEL_IDS = ["uni2h"];

export const useWorkspace = create<WorkspaceState>()(
  persist(
    (set, get) => ({
      items: [],
      results: {},
      history: [],
      settings: DEFAULT_SETTINGS,
      viewer: DEFAULT_VIEWER,
      selection: null,
      running: false,
      stopRequested: false,
      rejected: [],
      recovery: null,
      setRecovery: (recovery) => set({ recovery }),
      addFiles: (files) => {
        const rejected = files.flatMap((file) => {
          const error = describeClientRejection(file);
          return error ? [{ name: file.name, error }] : [];
        });
        const accepted = files.filter((file) => !describeClientRejection(file)).map(toQueueItem);
        set((state) => ({
          items: [...state.items, ...accepted],
          rejected,
          selection: state.selection ?? (accepted[0] ? { kind: "item", id: accepted[0].id } : null),
        }));
      },
      dismissRejected: () => set({ rejected: [] }),
      removeItem: (id) => {
        const item = get().items.find((i) => i.id === id);
        if (!item || item.status === "running") return;
        revoke(item);
        set((state) => ({
          items: state.items.filter((i) => i.id !== id),
          selection: state.selection?.kind === "item" && state.selection.id === id ? null : state.selection,
        }));
      },
      clearFinished: () => {
        const finished = get().items.filter((i) => i.status !== "queued" && i.status !== "running");
        finished.forEach(revoke);
        const finishedIds = new Set(finished.map((i) => i.id));
        set((state) => ({
          items: state.items.filter((i) => !finishedIds.has(i.id)),
          selection:
            state.selection?.kind === "item" && finishedIds.has(state.selection.id) ? null : state.selection,
        }));
      },
      updateItem: (id, patch) =>
        set((state) => ({ items: state.items.map((i) => (i.id === id ? { ...i, ...patch } : i)) })),
      select: (selection) => set({ selection }),
      putResult: (result) => set((state) => ({ results: { ...state.results, [result.id]: result } })),
      addHistory: (entry) =>
        set((state) => ({ history: [entry, ...state.history.filter((h) => h.id !== entry.id)].slice(0, MAX_HISTORY) })),
      removeHistory: (id) => set((state) => ({ history: state.history.filter((h) => h.id !== id) })),
      clearHistory: () => set({ history: [] }),
      setSettings: (patch) => set((state) => ({ settings: { ...state.settings, ...patch } })),
      setViewer: (patch) => set((state) => ({ viewer: { ...state.viewer, ...patch } })),
      setRunning: (running) => set({ running, stopRequested: running ? false : get().stopRequested }),
      requestStop: () => set({ stopRequested: true }),
    }),
    {
      name: "breakhis-workbench:v1",
      storage: createJSONStorage(() => (typeof window === "undefined" ? serverStorage : window.localStorage)),
      skipHydration: true,
      version: PERSIST_VERSION,
      migrate: (persisted, version) => {
        const state = (persisted ?? {}) as Partial<Pick<WorkspaceState, "history" | "settings" | "viewer">>;
        if (version >= PERSIST_VERSION) return state;
        const viewer = version < 1 ? { ...DEFAULT_VIEWER, ...state.viewer, opacity: DEFAULT_VIEWER.opacity } : state.viewer;
        const settings =
          state.settings && RETIRED_MODEL_IDS.includes(state.settings.modelId)
            ? { ...state.settings, modelId: DEFAULT_SETTINGS.modelId }
            : state.settings;
        return { ...state, viewer, settings };
      },
      partialize: (state) => ({ history: state.history, settings: state.settings, viewer: state.viewer }),
    },
  ),
);

export function selectedItem(state: Pick<WorkspaceState, "items" | "selection">): QueueItem | null {
  const { selection } = state;
  if (selection?.kind !== "item") return null;
  return state.items.find((i) => i.id === selection.id) ?? null;
}

export function selectedResultId(state: Pick<WorkspaceState, "items" | "selection">): string | null {
  const { selection } = state;
  if (!selection) return null;
  if (selection.kind === "result") return selection.id;
  return selectedItem(state)?.resultId ?? null;
}
