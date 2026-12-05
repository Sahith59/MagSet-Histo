"use client";

import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Notice } from "@/components/ui/misc";
import { API_BASE, ENV_MODE } from "@/lib/api";
import { useApiStatus } from "@/lib/store/api-status";

function useSecondsUntil(target: number | null): number | null {
  const [now, setNow] = useState<number | null>(null);
  useEffect(() => {
    if (target === null) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [target]);
  if (target === null || now === null) return null;
  return Math.max(0, Math.ceil((target - now) / 1000));
}

export function ConnectionBanner() {
  const { mode, connection, health, healthError, nextRetryAt, requestCheck, setMode } = useApiStatus();
  const seconds = useSecondsUntil(connection === "offline" ? nextRetryAt : null);

  if (mode === "mock") {
    if (ENV_MODE === "mock") return null;
    return (
      <div className="mx-auto w-full max-w-[1680px] px-4 pt-4 md:px-8 print:hidden">
        <Notice
          tone="info"
          title="Showing mock data for this session"
          actions={
            <Button size="sm" onClick={() => setMode("live")}>
              Switch back to the live API
            </Button>
          }
        >
          Results are generated in the browser to exercise the interface. They are not model outputs.
        </Notice>
      </div>
    );
  }

  if (connection === "offline") {
    return (
      <div className="mx-auto w-full max-w-[1680px] px-4 pt-4 md:px-8 print:hidden">
        <Notice
          tone="danger"
          role="alert"
          title={`The API at ${API_BASE} is not responding`}
          actions={
            <>
              <Button size="sm" variant="primary" onClick={requestCheck}>
                Retry now
              </Button>
              <Button size="sm" onClick={() => setMode("mock")}>
                Use mock data for this session
              </Button>
            </>
          }
        >
          <p>
            Start it from the repository root with <code className="font-semibold text-ink">app/run_api.sh</code>. This
            page checks again on its own{seconds !== null ? ` in ${seconds} s` : ""} and reconnects when it answers.
          </p>
          {healthError?.detail ? <p className="mt-1 text-cap">Last error: {healthError.detail}</p> : null}
        </Notice>
      </div>
    );
  }

  const loading = health?.models.filter((m) => m.status === "loading") ?? [];
  if (loading.length > 0) {
    return (
      <div className="mx-auto w-full max-w-[1680px] px-4 pt-4 md:px-8 print:hidden">
        <Notice tone="caution" role="status" title="Model weights are loading on the server">
          {loading.map((m) => m.id).join(", ")} will be selectable when loading finishes. This page refreshes the
          status every few seconds.
        </Notice>
      </div>
    );
  }

  return null;
}
