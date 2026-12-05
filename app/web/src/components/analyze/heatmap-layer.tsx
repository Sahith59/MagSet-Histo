"use client";

import { useEffect, useMemo, useRef } from "react";
import type { Heatmap } from "@/lib/api";
import { hasOverlayImage, heatmapImageData, renderSize, toGrid } from "@/lib/heatmap";

interface HeatmapLayerProps {
  heatmap: Heatmap;
  aspect: number;
  opacity: number;
}

/**
 * Shows the API's overlay PNG, which the server places over exactly the region the encoders saw.
 * Only if that image is missing is the coarse `raw` grid drawn here, stretched over the whole photo.
 */
export function HeatmapLayer({ heatmap, aspect, opacity }: HeatmapLayerProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const useImage = hasOverlayImage(heatmap.overlay);
  const grid = useMemo(() => (useImage ? null : toGrid(heatmap.raw)), [useImage, heatmap.raw]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !grid) return;
    const { width, height } = renderSize(grid, aspect);
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d")?.putImageData(heatmapImageData(grid, width, height), 0, 0);
  }, [grid, aspect]);

  const style = { opacity, transition: "opacity 150ms ease-out" };
  if (useImage) {
    return (
      // eslint-disable-next-line @next/next/no-img-element -- data URL from the API, not an optimisable asset
      <img
        src={heatmap.overlay}
        alt=""
        aria-hidden="true"
        draggable={false}
        data-testid="heatmap-layer"
        className="pointer-events-none absolute inset-0 size-full outline-none"
        style={style}
      />
    );
  }
  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      data-testid="heatmap-layer"
      className="pointer-events-none absolute inset-0 size-full"
      style={style}
    />
  );
}
