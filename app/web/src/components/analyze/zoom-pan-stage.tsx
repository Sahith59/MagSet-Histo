"use client";

import clsx from "clsx";
import { motion } from "framer-motion";
import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode, type RefObject } from "react";
import { SPRING } from "@/lib/motion";
import { GlassSlide } from "./glass-slide";
import type { ZoomPan } from "./use-zoom-pan";

const KEY_PAN_PX = 48;
const WHEEL_SENSITIVITY = 0.0018;

interface PaneProps {
  aspect: number;
  zoom: ZoomPan;
  label: string;
  caption?: string;
  measure: boolean;
  children: ReactNode;
}

function usePinchAndDrag(zoom: ZoomPan, stageRef: RefObject<HTMLDivElement | null>) {
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const pinchDistance = useRef<number | null>(null);
  const [tracking, setTracking] = useState(false);

  function centreOffset(clientX: number, clientY: number) {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect) return { dx: 0, dy: 0 };
    return { dx: clientX - rect.left - rect.width / 2, dy: clientY - rect.top - rect.height / 2 };
  }

  function onPointerDown(event: PointerEvent<HTMLDivElement>) {
    event.currentTarget.setPointerCapture(event.pointerId);
    pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    setTracking(true);
  }

  function onPointerMove(event: PointerEvent<HTMLDivElement>) {
    const previous = pointers.current.get(event.pointerId);
    if (!previous) return;
    pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointers.current.size === 2) {
      const [a, b] = [...pointers.current.values()];
      const distance = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinchDistance.current) {
        zoom.zoomBy(distance / pinchDistance.current, centreOffset((a.x + b.x) / 2, (a.y + b.y) / 2));
      }
      pinchDistance.current = distance;
      return;
    }
    zoom.panBy(event.clientX - previous.x, event.clientY - previous.y);
  }

  function onPointerUp(event: PointerEvent<HTMLDivElement>) {
    pointers.current.delete(event.pointerId);
    if (pointers.current.size < 2) pinchDistance.current = null;
    if (pointers.current.size === 0) setTracking(false);
  }

  return { onPointerDown, onPointerMove, onPointerUp, onPointerCancel: onPointerUp, centreOffset, tracking };
}

function Pane({ aspect, zoom, label, caption, measure, children }: PaneProps) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [base, setBase] = useState<{ width: number; height: number } | null>(null);
  const gestures = usePinchAndDrag(zoom, stageRef);
  const { setBounds, zoomBy, panBy, reset } = zoom;

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      const baseWidth = Math.min(width, height * aspect);
      const next = { width: baseWidth, height: baseWidth / aspect };
      setBase(next);
      if (measure) setBounds({ stageWidth: width, stageHeight: height, baseWidth: next.width, baseHeight: next.height });
    });
    observer.observe(stage);
    return () => observer.disconnect();
  }, [aspect, measure, setBounds]);

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage) return;
    function onWheel(event: WheelEvent) {
      event.preventDefault();
      const rect = stage!.getBoundingClientRect();
      zoomBy(Math.exp(-event.deltaY * WHEEL_SENSITIVITY), {
        dx: event.clientX - rect.left - rect.width / 2,
        dy: event.clientY - rect.top - rect.height / 2,
      });
    }
    stage.addEventListener("wheel", onWheel, { passive: false });
    return () => stage.removeEventListener("wheel", onWheel);
  }, [zoomBy]);

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const actions: Record<string, () => void> = {
      "+": () => zoomBy(1.25),
      "=": () => zoomBy(1.25),
      "-": () => zoomBy(0.8),
      "0": reset,
      ArrowLeft: () => panBy(KEY_PAN_PX, 0),
      ArrowRight: () => panBy(-KEY_PAN_PX, 0),
      ArrowUp: () => panBy(0, KEY_PAN_PX),
      ArrowDown: () => panBy(0, -KEY_PAN_PX),
    };
    const action = actions[event.key];
    if (!action) return;
    event.preventDefault();
    action();
  }

  const { scale, x, y } = zoom.view;
  return (
    <figure className="relative flex min-h-0 min-w-0 flex-1 flex-col">
      <div
        ref={stageRef}
        role="group"
        tabIndex={0}
        aria-label={`${label}. Drag or use arrow keys to pan, scroll or press plus and minus to zoom, 0 to fit.`}
        onKeyDown={onKeyDown}
        onDoubleClick={(event) => zoomBy(2, gestures.centreOffset(event.clientX, event.clientY))}
        onPointerDown={gestures.onPointerDown}
        onPointerMove={gestures.onPointerMove}
        onPointerUp={gestures.onPointerUp}
        onPointerCancel={gestures.onPointerCancel}
        className={clsx(
          "relative min-h-0 flex-1 touch-none overflow-hidden p-4 select-none sm:p-6",
          "focus-visible:outline-2 focus-visible:-outline-offset-4 focus-visible:outline-[#8fa6ff]",
          scale > 1 ? "cursor-grab active:cursor-grabbing" : "cursor-zoom-in",
        )}
      >
        {base ? (
          <motion.div
            className="absolute will-change-transform"
            style={{
              width: base.width,
              height: base.height,
              left: `calc(50% - ${base.width / 2}px)`,
              top: `calc(50% - ${base.height / 2}px)`,
            }}
            initial={false}
            animate={{ x, y, scale }}
            transition={gestures.tracking ? { duration: 0 } : SPRING.glide}
          >
            <GlassSlide>{children}</GlassSlide>
          </motion.div>
        ) : null}
      </div>
      {caption ? (
        <figcaption className="pointer-events-none absolute top-3 left-3 rounded-full bg-[rgb(10_13_20/0.66)] px-2.5 py-1 text-[12px] font-semibold text-white shadow-[0_0_0_1px_rgb(255_255_255/0.12)] backdrop-blur-md">
          {caption}
        </figcaption>
      ) : null}
    </figure>
  );
}

interface StageProps {
  aspect: number;
  zoom: ZoomPan;
  split: boolean;
  renderPane: (pane: "photo" | "overlay") => ReactNode;
  className?: string;
}

const MAX_STAGE = "max-h-[min(68vh,720px)]";

/** One pane, or two panes that share zoom and pan so the same tissue stays aligned. */
export function ZoomPanStage({ aspect, zoom, split, renderPane, className }: StageProps) {
  return (
    <div
      className={clsx("stage-well flex w-full min-w-0 gap-px", MAX_STAGE, !split && "min-h-[260px]", className)}
      style={{ aspectRatio: split ? 2 * aspect : aspect, width: "100%" }}
    >
      {split ? (
        <>
          <Pane aspect={aspect} zoom={zoom} measure label="Photo" caption="Photo">
            {renderPane("photo")}
          </Pane>
          <Pane aspect={aspect} zoom={zoom} measure={false} label="Photo with heatmap" caption="With heatmap">
            {renderPane("overlay")}
          </Pane>
        </>
      ) : (
        <Pane aspect={aspect} zoom={zoom} measure label="Photo with heatmap">
          {renderPane("overlay")}
        </Pane>
      )}
    </div>
  );
}
