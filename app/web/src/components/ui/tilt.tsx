"use client";

import clsx from "clsx";
import { motion, useMotionValue, useReducedMotion, useSpring, useTransform } from "framer-motion";
import type { PointerEvent, ReactNode } from "react";
import { SPRING } from "@/lib/motion";

interface TiltProps {
  children: ReactNode;
  className?: string;
  max?: number;
  lift?: boolean;
}

/** Tilts toward a fine pointer, capped at `max` degrees; flat for touch and reduced motion. */
export function Tilt({ children, className, max = 6, lift = true }: TiltProps) {
  const reduce = useReducedMotion();
  const px = useMotionValue(0);
  const py = useMotionValue(0);
  const rotateX = useSpring(useTransform(py, [-0.5, 0.5], [max, -max]), SPRING.gentle);
  const rotateY = useSpring(useTransform(px, [-0.5, 0.5], [-max, max]), SPRING.gentle);
  const z = useSpring(0, SPRING.gentle);
  const scale = useTransform(z, [0, 1], [1, 1.012]);

  function onPointerMove(event: PointerEvent<HTMLDivElement>) {
    if (reduce || event.pointerType !== "mouse") return;
    const rect = event.currentTarget.getBoundingClientRect();
    px.set((event.clientX - rect.left) / rect.width - 0.5);
    py.set((event.clientY - rect.top) / rect.height - 0.5);
    if (lift) z.set(1);
  }

  function onPointerLeave() {
    px.set(0);
    py.set(0);
    z.set(0);
  }

  return (
    <div className={clsx("[perspective:1100px]", className)}>
      <motion.div
        onPointerMove={onPointerMove}
        onPointerLeave={onPointerLeave}
        style={reduce ? undefined : { rotateX, rotateY, scale }}
        className="h-full [transform-style:preserve-3d] will-change-transform"
      >
        {children}
      </motion.div>
    </div>
  );
}
