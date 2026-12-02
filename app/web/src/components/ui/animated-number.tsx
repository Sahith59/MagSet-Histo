"use client";

import { animate, useReducedMotion } from "framer-motion";
import { useEffect, useRef } from "react";
import { DURATION, EASE_OUT } from "@/lib/motion";

interface AnimatedNumberProps {
  value: number;
  format: (value: number) => string;
  animateIn?: boolean;
  from?: number;
  delay?: number;
  className?: string;
}

/**
 * Renders the final value on the server and in tests; on the client it counts up from `from` once.
 * Text is written to the node directly, so counting never re-renders React.
 */
export function AnimatedNumber({ value, format, animateIn = true, from = 0, delay = 0, className }: AnimatedNumberProps) {
  const node = useRef<HTMLSpanElement>(null);
  const previous = useRef<number | null>(null);
  const reduce = useReducedMotion();

  useEffect(() => {
    const element = node.current;
    if (!element) return;
    const start = previous.current ?? from;
    previous.current = value;
    if (!animateIn || reduce || start === value) {
      element.textContent = format(value);
      return;
    }
    const controls = animate(start, value, {
      duration: DURATION.slow,
      delay,
      ease: EASE_OUT,
      onUpdate: (v) => {
        element.textContent = format(v);
      },
    });
    return () => controls.stop();
  }, [value, format, animateIn, from, delay, reduce]);

  return (
    <span ref={node} className={className}>
      {format(value)}
    </span>
  );
}
