"use client";

import { useCallback, useRef, useState } from "react";

export interface View {
  scale: number;
  x: number;
  y: number;
}

export interface Bounds {
  stageWidth: number;
  stageHeight: number;
  baseWidth: number;
  baseHeight: number;
}

export const MIN_SCALE = 1;
export const MAX_SCALE = 8;
const IDENTITY: View = { scale: 1, x: 0, y: 0 };

function clampScale(scale: number): number {
  return Math.min(MAX_SCALE, Math.max(MIN_SCALE, scale));
}

function clampView(view: View, bounds: Bounds | null): View {
  if (!bounds) return view;
  const limitX = Math.max(0, (bounds.baseWidth * view.scale - bounds.stageWidth) / 2);
  const limitY = Math.max(0, (bounds.baseHeight * view.scale - bounds.stageHeight) / 2);
  return {
    scale: view.scale,
    x: Math.min(limitX, Math.max(-limitX, view.x)),
    y: Math.min(limitY, Math.max(-limitY, view.y)),
  };
}

/** Zoom and pan state shared by one or two synchronised panes. Focus points are relative to the stage centre. */
export function useZoomPan() {
  const [view, setViewState] = useState<View>(IDENTITY);
  const boundsRef = useRef<Bounds | null>(null);

  const setBounds = useCallback((bounds: Bounds) => {
    boundsRef.current = bounds;
    setViewState((current) => clampView(current, bounds));
  }, []);

  const zoomBy = useCallback(
    (factor: number, focus?: { dx: number; dy: number }) => {
      setViewState((current) => {
        const scale = clampScale(current.scale * factor);
        const point = focus ?? { dx: 0, dy: 0 };
        const qx = (point.dx - current.x) / current.scale;
        const qy = (point.dy - current.y) / current.scale;
        return clampView({ scale, x: point.dx - scale * qx, y: point.dy - scale * qy }, boundsRef.current);
      });
    },
    [],
  );

  const panBy = useCallback((dx: number, dy: number) => {
    setViewState((current) => clampView({ ...current, x: current.x + dx, y: current.y + dy }, boundsRef.current));
  }, []);

  const reset = useCallback(() => setViewState(IDENTITY), []);

  return { view, setBounds, zoomBy, panBy, reset };
}

export type ZoomPan = ReturnType<typeof useZoomPan>;
