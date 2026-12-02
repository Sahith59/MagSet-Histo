"use client";

import { useEffect } from "react";
import { describeError, getApi, type Health } from "@/lib/api";
import { useApiStatus } from "@/lib/store/api-status";

const HEALTHY_POLL_MS = 15_000;
const LOADING_POLL_MS = 2_500;
const MAX_BACKOFF_MS = 30_000;
const BASE_BACKOFF_MS = 2_000;

function statusesChanged(health: Health): boolean {
  const models = useApiStatus.getState().models;
  if (!models) return true;
  return health.models.some((m) => models.find((card) => card.id === m.id)?.status !== m.status);
}

/** Polls GET /api/health with backoff while offline and refreshes model cards when statuses change. */
export function ApiStatusController() {
  const mode = useApiStatus((s) => s.mode);
  const checkNonce = useApiStatus((s) => s.checkNonce);

  useEffect(() => {
    const api = getApi(mode);
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let cancelled = false;

    async function loadModels() {
      try {
        const models = await api.models(controller.signal);
        if (!cancelled) useApiStatus.getState().setModels(models, null);
      } catch (error) {
        if (!cancelled) useApiStatus.getState().setModels(useApiStatus.getState().models, describeError(error));
      }
    }

    async function check() {
      try {
        const health = await api.health(controller.signal);
        if (cancelled) return;
        const shouldReloadModels = statusesChanged(health);
        useApiStatus.getState().reportHealth(health);
        if (shouldReloadModels) void loadModels();
        const loading = health.models.some((m) => m.status === "loading");
        timer = setTimeout(check, loading ? LOADING_POLL_MS : HEALTHY_POLL_MS);
      } catch (error) {
        if (cancelled) return;
        const failures = useApiStatus.getState().failures;
        const delay = Math.min(MAX_BACKOFF_MS, BASE_BACKOFF_MS * 2 ** failures);
        useApiStatus.getState().reportHealthFailure(describeError(error), Date.now() + delay);
        timer = setTimeout(check, delay);
      }
    }

    void check();
    return () => {
      cancelled = true;
      controller.abort();
      clearTimeout(timer);
    };
  }, [mode, checkNonce]);

  return null;
}
