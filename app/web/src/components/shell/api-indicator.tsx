"use client";

import clsx from "clsx";
import { useApiStatus } from "@/lib/store/api-status";

type Tone = "ok" | "busy" | "down" | "mock" | "pending";

const DOT: Record<Tone, string> = {
  ok: "bg-[#12a26b]",
  busy: "bg-[#d99a1e]",
  down: "bg-danger",
  mock: "bg-ink-3",
  pending: "border border-ink-3 bg-transparent",
};

export function useIndicator(): { tone: Tone; label: string; detail: string | null } {
  const { mode, connection, health } = useApiStatus();
  if (mode === "mock") return { tone: "mock", label: "Mock data", detail: null };
  if (connection === "checking" && !health) return { tone: "pending", label: "Connecting", detail: null };
  if (connection === "offline") return { tone: "down", label: "API offline", detail: null };
  const loading = health?.models.some((m) => m.status === "loading");
  if (loading) return { tone: "busy", label: "Model loading", detail: health?.device ?? null };
  if (health?.status === "degraded") return { tone: "busy", label: "API degraded", detail: health.device };
  return { tone: "ok", label: "API ready", detail: health ? `on ${health.device.toUpperCase()}` : null };
}

export function ApiIndicator() {
  const { tone, label, detail } = useIndicator();
  return (
    <div
      role="status"
      aria-live="polite"
      className={clsx(
        "flex h-8 items-center gap-2 rounded-full px-3 text-[12px] font-semibold whitespace-nowrap",
        tone === "mock" ? "border border-dashed border-rule-strong bg-surface text-ink" : "key text-ink",
      )}
    >
      <span aria-hidden="true" className="relative flex size-2 shrink-0">
        {tone === "ok" || tone === "busy" ? (
          <span
            className={clsx(
              "absolute inset-0 rounded-full motion-safe:animate-[pulse-ring_2.4s_ease-out_infinite]",
              DOT[tone],
            )}
          />
        ) : null}
        <span className={clsx("relative size-2 rounded-full", DOT[tone])} />
      </span>
      <span>{label}</span>
      {detail ? <span className="hidden font-medium text-ink-3 lg:inline">{detail}</span> : null}
    </div>
  );
}
