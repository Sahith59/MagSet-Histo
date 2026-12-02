"use client";

import clsx from "clsx";
import { motion } from "framer-motion";
import { AnimatedNumber } from "@/components/ui/animated-number";
import { formatProb } from "@/lib/format";
import { SPRING } from "@/lib/motion";

interface ProbabilityRulerProps {
  p: number;
  threshold: number;
  animate?: boolean;
}

function labelAlignment(p: number): string {
  if (p < 0.08) return "translate-x-0";
  if (p > 0.92) return "-translate-x-full";
  return "-translate-x-1/2";
}

/** Step 1 as a 0-1 scale: benign zone, malignant zone, the threshold notch and the photo's score on a spring. */
export function ProbabilityRuler({ p, threshold, animate = true }: ProbabilityRulerProps) {
  const value = Math.min(1, Math.max(0, p));
  const cut = Math.min(1, Math.max(0, threshold));
  const thresholdNearEnd = cut < 0.25 || cut > 0.75;
  const malignant = value >= cut;

  return (
    <div
      role="img"
      aria-label={`P(malignant) ${formatProb(value)} on a scale from 0 to 1. Threshold ${formatProb(cut)}.`}
      className="relative mt-10 mb-8 overflow-x-clip px-px"
    >
      <div className="flex h-3 overflow-hidden rounded-full shadow-track">
        <div className="bg-[linear-gradient(90deg,color-mix(in_oklab,var(--benign-wash)_70%,var(--surface)),var(--benign-wash))]" style={{ width: `${cut * 100}%` }} />
        <div className="flex-1 bg-[linear-gradient(90deg,var(--malignant-wash),color-mix(in_oklab,var(--malignant-wash)_70%,var(--malignant)_12%))]" />
      </div>
      <div aria-hidden="true" className="absolute -top-1 -bottom-1 w-0.5 -translate-x-1/2 rounded-full bg-ink-2/70" style={{ left: `${cut * 100}%` }} />
      <motion.div
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-0 left-0 w-full"
        initial={animate ? { x: "0%" } : false}
        animate={{ x: `${value * 100}%` }}
        transition={{ ...SPRING.gentle, delay: animate ? 0.2 : 0 }}
      >
        <div
          className={clsx(
            "absolute -top-[5px] -bottom-[5px] -left-[7px] w-3.5 rounded-full",
            "shadow-[inset_0_1px_0_rgb(255_255_255/0.5),0_0_0_2px_var(--surface),0_2px_6px_rgb(21_27_43/0.35)]",
            malignant ? "bg-malignant" : "bg-benign",
          )}
        />
        <div
          className={clsx(
            "tabular absolute -top-9 left-0 rounded-[8px] px-2 py-0.5 text-ui font-bold text-on-ink",
            "shadow-[inset_0_1px_0_rgb(255_255_255/0.2),0_4px_10px_-3px_rgb(21_27_43/0.4)]",
            malignant ? "bg-malignant" : "bg-benign",
            labelAlignment(value),
          )}
        >
          <AnimatedNumber value={value} format={formatProb} animateIn={animate} delay={0.2} />
        </div>
      </motion.div>
      <div aria-hidden="true" className="tabular absolute top-full mt-2 w-full text-[12px] font-medium text-ink-3">
        <span className="absolute left-0">
          0 <span className="font-semibold text-benign">benign</span>
        </span>
        {!thresholdNearEnd ? (
          <span className="absolute -translate-x-1/2 whitespace-nowrap text-ink-2" style={{ left: `${cut * 100}%` }}>
            {formatProb(cut)} threshold
          </span>
        ) : null}
        <span className="absolute right-0">
          <span className="font-semibold text-malignant">malignant</span> 1
        </span>
      </div>
    </div>
  );
}
