import type { Transition } from "framer-motion";

/** Shared motion values (DESIGN.md, Motion). Components import these instead of inline numbers. */
export const DURATION = { instant: 0.08, fast: 0.18, normal: 0.32, slow: 0.6 } as const;

export const EASE_OUT: [number, number, number, number] = [0.22, 1, 0.36, 1];
export const EASE_IN_OUT: [number, number, number, number] = [0.4, 0, 0.2, 1];

export const SPRING = {
  snappy: { type: "spring", stiffness: 520, damping: 38, mass: 0.8 },
  gentle: { type: "spring", stiffness: 170, damping: 24 },
  instant: { type: "spring", stiffness: 700, damping: 42 },
  glide: { type: "spring", stiffness: 260, damping: 32, mass: 0.9 },
} as const satisfies Record<string, Transition>;

export const STAGGER = 0.05;

export const fadeSwap = {
  initial: { opacity: 0 },
  animate: { opacity: 1, transition: { duration: DURATION.fast, ease: EASE_OUT } },
  exit: { opacity: 0, transition: { duration: DURATION.instant } },
} as const;
