"use client";

import clsx from "clsx";
import { motion } from "framer-motion";
import Link from "next/link";
import { useEffect } from "react";
import { Hint } from "@/components/ui/hint";
import { Segmented } from "@/components/ui/segmented";
import { Switch } from "@/components/ui/switch";
import type { ModelCard } from "@/lib/api";
import { evaluationQualifier } from "@/lib/decision";
import { formatRate } from "@/lib/format";
import { CAM_METHODS, METHOD_NAMES, type CamMethod } from "@/lib/labels";
import { SPRING } from "@/lib/motion";
import { modelStatus, useApiStatus } from "@/lib/store/api-status";
import { useWorkspace } from "@/lib/store/workspace";

const STATUS_TEXT = { ready: null, loading: "Loading on the server", unavailable: "Not available" } as const;

const METHOD_DESCRIPTIONS: Record<CamMethod, string> = {
  gradcam: "Recommended. Blurring its red areas lowers the score most.",
  "gradcam++": "For comparison only: close to random on these transformers.",
};

function modelLine(card: ModelCard): string {
  if (card.encoders.length <= 1) return `One pathology encoder, ${card.encoders[0] ?? "frozen"}, reads the photo.`;
  return `${card.encoders.join(" and ")} both read the photo; their evidence is combined.`;
}

function ModelOption({ card, checked, disabled, status }: { card: ModelCard; checked: boolean; disabled: boolean; status: keyof typeof STATUS_TEXT }) {
  const setSettings = useWorkspace((s) => s.setSettings);
  const qualifier = evaluationQualifier(card);
  return (
    <label
      className={clsx(
        "group relative flex gap-3 rounded-[12px] p-3 transition-[box-shadow,background-color,transform] duration-200",
        checked
          ? "bg-surface shadow-[var(--bevel),0_0_0_1.5px_var(--accent),0_6px_16px_-8px_rgb(37_80_224/0.45)]"
          : "bg-surface-2 shadow-[0_0_0_1px_var(--rule)] hover:-translate-y-px hover:bg-surface hover:shadow-[var(--bevel),0_0_0_1px_rgb(21_27_43/0.1),0_6px_14px_-8px_rgb(21_27_43/0.25)]",
        disabled && !checked && "pointer-events-none opacity-55",
        "has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-accent",
      )}
    >
      <input
        type="radio"
        name="model"
        value={card.id}
        checked={checked}
        disabled={disabled}
        onChange={() => setSettings({ modelId: card.id })}
        className="sr-only"
      />
      <span
        aria-hidden="true"
        className={clsx(
          "mt-0.5 flex size-[18px] shrink-0 items-center justify-center rounded-full transition-colors duration-150",
          checked ? "bg-accent shadow-[0_0_0_1px_var(--accent-strong)]" : "bg-surface shadow-[inset_0_1px_2px_rgb(21_27_43/0.12),0_0_0_1px_var(--rule-strong)]",
        )}
      >
        {checked ? (
          <motion.span initial={{ scale: 0 }} animate={{ scale: 1 }} transition={SPRING.snappy} className="size-[7px] rounded-full bg-white" />
        ) : null}
      </span>
      <span className="min-w-0 flex-1">
        <span className="flex items-center justify-between gap-2">
          <span className="text-ui font-semibold text-ink">{card.name}</span>
        </span>
        <span className="mt-0.5 block text-cap text-ink-2">{modelLine(card)}</span>
        <span className="mt-2 flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
          <span className="tabular text-ui font-semibold text-ink">
            {formatRate(card.evaluation.five_category_accuracy)}
            <span className="ml-1 text-cap font-medium text-ink-3">five-category</span>
          </span>
          <span className="tabular text-ui font-semibold text-ink">
            {formatRate(card.evaluation.binary_accuracy)}
            <span className="ml-1 text-cap font-medium text-ink-3">binary</span>
          </span>
        </span>
        <span className="mt-0.5 block text-[12px] leading-4 text-ink-3">
          Test, mean of {card.evaluation.splits} patient splits{qualifier ? ` (${qualifier})` : ""}
        </span>
        {STATUS_TEXT[status] ? (
          <span className="mt-1 block text-cap font-semibold text-caution">{STATUS_TEXT[status]}</span>
        ) : null}
      </span>
    </label>
  );
}

function ModelOptions() {
  const models = useApiStatus((s) => s.models);
  const health = useApiStatus((s) => s.health);
  const modelsError = useApiStatus((s) => s.modelsError);
  const offline = useApiStatus((s) => s.mode === "live" && s.connection === "offline");
  const settings = useWorkspace((s) => s.settings);
  const setSettings = useWorkspace((s) => s.setSettings);
  const running = useWorkspace((s) => s.running);

  useEffect(() => {
    if (!models || models.length === 0) return;
    if (models.some((m) => m.id === settings.modelId)) return;
    const ready = models.find((m) => modelStatus({ health, models }, m.id).status === "ready") ?? models[0];
    setSettings({ modelId: ready.id });
  }, [models, health, settings.modelId, setSettings]);

  if (!models) {
    return (
      <p className="rounded-[12px] bg-sunken px-3 py-3 text-ui text-ink-2 shadow-track">
        {offline
          ? "Model list unavailable while the API is offline."
          : modelsError
            ? `Model list unavailable: ${modelsError.title.toLowerCase()}.`
            : "Waiting for the model list from the API."}
      </p>
    );
  }

  return (
    <div className="flex flex-col gap-2">
      {models.map((card) => {
        const { status } = modelStatus({ health, models }, card.id);
        return (
          <ModelOption
            key={card.id}
            card={card}
            status={status}
            checked={settings.modelId === card.id}
            disabled={status !== "ready" || running}
          />
        );
      })}
    </div>
  );
}

export function RunSettings() {
  const settings = useWorkspace((s) => s.settings);
  const setSettings = useWorkspace((s) => s.setSettings);
  const running = useWorkspace((s) => s.running);
  const methodOptions = CAM_METHODS.map((m) => ({
    value: m,
    label: METHOD_NAMES[m],
    disabled: running || !settings.explain,
    description: METHOD_DESCRIPTIONS[m],
  }));

  return (
    <section aria-labelledby="settings-title" className="card p-4">
      <h2 id="settings-title" className="text-body font-semibold text-ink">
        Run settings
      </h2>
      <p className="text-cap text-ink-3">Applied to queued photos when you press Analyze.</p>
      <fieldset className="mt-3" disabled={running}>
        <legend className="mb-2 flex items-center gap-1.5 text-cap font-semibold text-ink-2">
          Model
          <Hint label="About the model">
            UNI2-h + CONCH answers two questions from one photo. Figures are the model card&apos;s{" "}
            <strong>test accuracy, mean over patient splits</strong>. Five-category counts the exact answer; binary
            counts benign versus malignant only.{" "}
            <Link href="/models" className="font-semibold text-accent underline underline-offset-2">
              Model card
            </Link>
          </Hint>
        </legend>
        <ModelOptions />
      </fieldset>
      <div className="mt-4 border-t border-rule pt-4">
        <Switch
          label="Heatmaps"
          description="Show where each step found its evidence. Off is faster."
          checked={settings.explain}
          disabled={running}
          onChange={(explain) => setSettings({ explain })}
        />
        <Segmented<CamMethod>
          legend="Heatmap method"
          className="mt-3"
          stretch
          hint={
            <Hint label="About heatmap methods">
              Both methods explain the same prediction. <strong>Grad-CAM</strong> weights each region of
              each encoder&apos;s last layer by how much it raised the score; blurring its red areas lowers the score far more
              than blurring random areas. <strong>Grad-CAM++</strong> is the standard formula, but it assumes CNN
              features that are never negative, so on these transformers its maps were close to random in the same check.
              The method changes the map, never the answer.
            </Hint>
          }
          options={methodOptions}
          value={settings.method}
          onChange={(method) => setSettings({ method })}
        />
      </div>
    </section>
  );
}
