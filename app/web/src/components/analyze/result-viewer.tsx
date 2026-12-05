"use client";

import { AnimatePresence, motion } from "framer-motion";
import { Maximize, Minus, Plus } from "lucide-react";
import { useId, type CSSProperties } from "react";
import { IconButton } from "@/components/ui/button";
import { Hint } from "@/components/ui/hint";
import { Segmented } from "@/components/ui/segmented";
import type { Heatmap, ModelCard, PredictResult } from "@/lib/api";
import { heatmapGradientCss } from "@/lib/colormap";
import { cropNote } from "@/lib/decision";
import { cropPlacement, viewRegion } from "@/lib/heatmap";
import { methodName, STEP1_TARGETS, TARGET_NAMES } from "@/lib/labels";
import { DURATION, EASE_OUT } from "@/lib/motion";
import { useWorkspace } from "@/lib/store/workspace";
import { HeatmapLayer } from "./heatmap-layer";
import { useZoomPan } from "./use-zoom-pan";
import { ZoomPanStage } from "./zoom-pan-stage";

const LEGEND_GRADIENT = heatmapGradientCss();

function pickMaps(result: PredictResult) {
  const step1 = result.heatmaps.find((h) => STEP1_TARGETS.includes(h.target)) ?? null;
  const subtype = result.heatmaps.find((h) => !STEP1_TARGETS.includes(h.target)) ?? null;
  return { step1, subtype };
}

function subtypeOptionLabel(result: PredictResult, map: Heatmap | null): string {
  if (!map) return "Step 2 map";
  const name = TARGET_NAMES[map.target];
  return result.step2.applied ? `Step 2: ${name.toLowerCase()}` : `Step 2: ${name.toLowerCase()} (not applied)`;
}

function Legend({ map, result, card }: { map: Heatmap; result: PredictResult; card: ModelCard | undefined }) {
  const target = TARGET_NAMES[map.target].toLowerCase();
  const referenceOnly = !STEP1_TARGETS.includes(map.target) && !result.step2.applied;
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-3 px-5 py-4">
      <div className="flex shrink-0 flex-col gap-1.5">
        <span
          aria-hidden="true"
          className="h-2 w-52 rounded-full shadow-[inset_0_0_0_1px_rgb(21_27_43/0.08)] sm:w-60"
          style={{ background: LEGEND_GRADIENT }}
        />
        <span aria-hidden="true" className="tabular relative h-4 text-[12px] text-ink-3">
          {[0, 0.5, 1].map((tick) => (
            <span
              key={tick}
              className={tick === 0 ? "absolute left-0" : tick === 1 ? "absolute right-0" : "absolute -translate-x-1/2"}
              style={tick === 0 || tick === 1 ? undefined : { left: `${tick * 100}%` }}
            >
              {tick}
            </span>
          ))}
        </span>
      </div>
      <p className="min-w-[16rem] flex-1 text-cap text-ink-2">
        {methodName(map.method)} for the <strong className="font-semibold text-ink">{target}</strong> answer: red areas
        raised that score most, blue areas least (scaled 0 to 1 within this photo).{" "}
        {referenceOnly ? "Step 2 did not run, so this map is for reference only. " : ""}
        It shows where the model drew evidence, not an outline of tumour.
        {cropNote(result.warnings, card) ? ` ${cropNote(result.warnings, card)}` : ""}
      </p>
    </div>
  );
}

export function ResultViewer({ result, card }: { result: PredictResult; card?: ModelCard }) {
  const viewer = useWorkspace((s) => s.viewer);
  const setViewer = useWorkspace((s) => s.setViewer);
  const zoom = useZoomPan();
  const { reset } = zoom;
  const opacityId = useId();
  const aspect = result.image.width / result.image.height;
  const maps = pickMaps(result);
  const active =
    viewer.map === "subtype" ? (maps.subtype ?? maps.step1) : (maps.step1 ?? maps.subtype);
  const split = viewer.layout === "split" && active !== null;
  // Like standard Grad-CAM figures, show the part of the photo the model read, with the map edge to edge.
  const region = viewRegion(active);
  const viewAspect = (aspect * (region[2] - region[0])) / (region[3] - region[1]);
  const subtypeName = maps.subtype ? TARGET_NAMES[maps.subtype.target].toLowerCase() : "subtype";
  const step1Name = maps.step1 ? TARGET_NAMES[maps.step1.target].toLowerCase() : result.step1.label;

  function renderPane(pane: "photo" | "overlay") {
    return (
      <div className="absolute" style={cropPlacement(region)}>
        {/* eslint-disable-next-line @next/next/no-img-element -- preview is a data URL returned by the API */}
        <img
          src={result.image.preview}
          alt={`Microscope photo ${result.filename}`}
          draggable={false}
          className="absolute inset-0 size-full outline-none"
        />
        {pane === "overlay" && active ? (
          <AnimatePresence initial={false}>
            <motion.div
              key={`${active.target}-${active.method}`}
              className="absolute inset-0"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1, transition: { duration: DURATION.normal, ease: EASE_OUT } }}
              exit={{ opacity: 0, transition: { duration: DURATION.fast } }}
            >
              <HeatmapLayer heatmap={active} aspect={aspect} opacity={viewer.opacity} />
            </motion.div>
          </AnimatePresence>
        ) : null}
      </div>
    );
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col" data-testid="result-viewer">
      <div className="flex flex-wrap items-start gap-x-6 gap-y-3 px-5 pt-4 pb-3">
        {active ? (
          <>
            <Segmented
              legend="Heatmap"
              size="sm"
              hint={
                <Hint label="About the heatmap target">
                  <strong>Step 1</strong> shows the evidence for the step-1 answer ({step1Name}). <strong>Step 2</strong>{" "}
                  shows the evidence for the {subtypeName} score. When step 1 says benign, step 2 does not run and its map
                  is for reference only.
                </Hint>
              }
              value={active === maps.subtype ? "subtype" : "malignant"}
              onChange={(map) => setViewer({ map })}
              options={[
                {
                  value: "malignant",
                  label: `Step 1: ${step1Name}`,
                  disabled: !maps.step1,
                  description: `Evidence for the ${step1Name} answer.`,
                },
                {
                  value: "subtype",
                  label: subtypeOptionLabel(result, maps.subtype),
                  disabled: !maps.subtype,
                  description: result.step2.applied
                    ? `Evidence for the ${subtypeName} score.`
                    : "Reference only: step 2 did not run.",
                },
              ]}
            />
            <Segmented
              legend="View"
              size="sm"
              value={viewer.layout}
              onChange={(layout) => setViewer({ layout })}
              options={[
                { value: "overlay", label: "Overlay", description: "Heatmap laid over the photo." },
                { value: "split", label: "Side by side", description: "Zoom and pan stay in sync." },
              ]}
            />
            <div className="flex w-44 flex-col">
              <label htmlFor={opacityId} className="mb-1.5 flex items-center justify-between text-cap font-semibold text-ink-2">
                Heatmap opacity <span className="tabular font-medium text-ink">{Math.round(viewer.opacity * 100)}%</span>
              </label>
              <input
                id={opacityId}
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={viewer.opacity}
                onChange={(event) => setViewer({ opacity: Number(event.target.value) })}
                className="range w-full"
                style={{ "--fill": `${viewer.opacity * 100}%` } as CSSProperties}
              />
              <p className="mt-0.5 text-cap text-ink-3">Never changes the scores.</p>
            </div>
          </>
        ) : (
          <p className="py-1 text-ui text-ink-2">Heatmaps were not requested for this photo.</p>
        )}
      </div>
      <div className="relative px-3">
        <ZoomPanStage aspect={viewAspect} zoom={zoom} split={split} renderPane={renderPane} className="overflow-hidden rounded-[14px]" />
        <div
          role="group"
          aria-label="Zoom"
          className="absolute right-6 bottom-3 flex items-center gap-0.5 rounded-full bg-[rgb(10_13_20/0.62)] p-1 text-white shadow-[0_0_0_1px_rgb(255_255_255/0.12),0_8px_20px_-6px_rgb(0_0_0/0.6)] backdrop-blur-md"
        >
          <IconButton
            label="Zoom out"
            size="sm"
            onClick={() => zoom.zoomBy(0.8)}
            disabled={zoom.view.scale <= 1}
            className="size-7 rounded-full text-white/85 hover:bg-white/12 hover:text-white disabled:text-white/35 disabled:hover:bg-transparent"
          >
            <Minus size={15} />
          </IconButton>
          <span className="tabular w-11 text-center text-cap font-semibold text-white" aria-live="polite">
            {Math.round(zoom.view.scale * 100)}%
          </span>
          <IconButton
            label="Zoom in"
            size="sm"
            onClick={() => zoom.zoomBy(1.25)}
            disabled={zoom.view.scale >= 8}
            className="size-7 rounded-full text-white/85 hover:bg-white/12 hover:text-white disabled:text-white/35 disabled:hover:bg-transparent"
          >
            <Plus size={15} />
          </IconButton>
          <button
            type="button"
            onClick={reset}
            className="ml-0.5 flex h-7 items-center gap-1.5 rounded-full bg-white/12 px-2.5 text-cap font-semibold text-white transition-colors duration-150 hover:bg-white/20"
          >
            <Maximize aria-hidden="true" size={13} />
            Fit
          </button>
        </div>
      </div>
      {active ? <Legend map={active} result={result} card={card} /> : <div className="h-3" />}
    </div>
  );
}
