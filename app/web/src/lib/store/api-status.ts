import { create } from "zustand";
import { ENV_MODE, type ApiMode, type DescribedError, type Health, type ModelCard } from "@/lib/api";

export type Connection = "checking" | "online" | "offline";

const MODE_KEY = "breakhis-workbench:mode";

interface ApiStatusState {
  mode: ApiMode;
  connection: Connection;
  health: Health | null;
  healthError: DescribedError | null;
  failures: number;
  nextRetryAt: number | null;
  checkNonce: number;
  models: ModelCard[] | null;
  modelsError: DescribedError | null;
  setMode: (mode: ApiMode) => void;
  restoreMode: () => void;
  requestCheck: () => void;
  reportHealth: (health: Health) => void;
  reportHealthFailure: (error: DescribedError, nextRetryAt: number) => void;
  setModels: (models: ModelCard[] | null, error: DescribedError | null) => void;
}

function storeSessionMode(mode: ApiMode): void {
  try {
    if (mode === ENV_MODE) sessionStorage.removeItem(MODE_KEY);
    else sessionStorage.setItem(MODE_KEY, mode);
  } catch {
    // Session storage can be unavailable (private mode); the switch still applies in memory.
  }
}

export const useApiStatus = create<ApiStatusState>()((set) => ({
  mode: ENV_MODE,
  connection: "checking",
  health: null,
  healthError: null,
  failures: 0,
  nextRetryAt: null,
  checkNonce: 0,
  models: null,
  modelsError: null,
  setMode: (mode) => {
    storeSessionMode(mode);
    set((state) => ({
      mode,
      connection: "checking",
      health: null,
      healthError: null,
      failures: 0,
      nextRetryAt: null,
      models: null,
      modelsError: null,
      checkNonce: state.checkNonce + 1,
    }));
  },
  restoreMode: () => {
    try {
      const stored = sessionStorage.getItem(MODE_KEY);
      if (stored === "mock" || stored === "live") set({ mode: stored });
    } catch {
      // Ignore unavailable storage.
    }
  },
  requestCheck: () => set((state) => ({ checkNonce: state.checkNonce + 1, connection: "checking" })),
  reportHealth: (health) =>
    set({ health, connection: "online", healthError: null, failures: 0, nextRetryAt: null }),
  reportHealthFailure: (error, nextRetryAt) =>
    set((state) => ({
      connection: "offline",
      healthError: error,
      failures: state.failures + 1,
      nextRetryAt,
      health: null,
    })),
  setModels: (models, modelsError) => set({ models, modelsError }),
}));

export function modelStatus(state: Pick<ApiStatusState, "health" | "models">, modelId: string) {
  const fromHealth = state.health?.models.find((m) => m.id === modelId);
  if (fromHealth) return { status: fromHealth.status, detail: fromHealth.detail ?? null };
  const card = state.models?.find((m) => m.id === modelId);
  return { status: card?.status ?? "unavailable", detail: null };
}
