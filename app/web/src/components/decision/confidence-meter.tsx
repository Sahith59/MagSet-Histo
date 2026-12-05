"use client";

import clsx from "clsx";
import { motion, useReducedMotion } from "framer-motion";
import { AnimatedNumber } from "@/components/ui/animated-number";
import { Hint } from "@/components/ui/hint";
import type { ModelCard } from "@/lib/api";
import { calibrationBin, calibrationSentence, confidenceBand, type ConfidenceBand } from "@/lib/decision";
import { formatRate } from "@/lib/format";
import { SPRING } from "@/lib/motion";

const RADIUS = 26;
const CIRCUMFERENCE = 2 * Math.PI * RADIUS;

const BAND_STYLE: Record<ConfidenceBand, { chip: string; ring: string }> = {
  High: { chip: "bg-accent-wash text-accent-strong", ring: "var(--accent)" },
  Moderate: { chip: "bg-sunken text-ink-2 shadow-track", ring: "var(--accent)" },
  Low: { chip: "bg-caution-wash text-caution", ring: "#d99a1e" },
  "Very low": { chip: "bg-caution-wash text-caution", ring: "#d99a1e" },
};

const DEFAULT_DEFINITION =
  "P(benign) for a benign answer, or P(malignant) x P(subtype | malignant) for a carcinoma answer.";

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

/** The probability of the answer given, as a ring gauge with its band and the card's calibration line. */
export function ConfidenceMeter({ confidence, card, animate = true }: { confidence: number; card: ModelCard | undefined; animate?: boolean }) {
  const reduce = useReducedMotion();
  const value = Math.min(1, Math.max(0, confidence));
  const band = confidenceBand(value);
  const sentence = calibrationSentence(card, value);
  const bin = calibrationBin(card, value);
  const calibration = card?.evaluation.confidence_calibration;
  const offset = CIRCUMFERENCE * (1 - value);
  const run = animate && !reduce;

  return (
    <div data-testid="confidence" className="mt-4 flex items-center gap-4 rounded-[14px] bg-surface p-3.5 shadow-[var(--bevel),0_0_0_1px_var(--rule),0_4px_12px_-8px_rgb(21_27_43/0.2)]">
      <div
        role="meter"
        aria-label={`Confidence ${percent(value)}, ${band.toLowerCase()}`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(value * 100)}
        className="relative size-[68px] shrink-0"
      >
        <svg viewBox="0 0 64 64" className="size-full -rotate-90" aria-hidden="true">
          <circle cx="32" cy="32" r={RADIUS} fill="none" stroke="var(--sunken)" strokeWidth="6" />
          <motion.circle
            cx="32"
            cy="32"
            r={RADIUS}
            fill="none"
            stroke={BAND_STYLE[band].ring}
            strokeWidth="6"
            strokeLinecap="round"
            strokeDasharray={CIRCUMFERENCE}
            initial={run ? { strokeDashoffset: CIRCUMFERENCE } : false}
            animate={{ strokeDashoffset: offset }}
            transition={{ ...SPRING.gentle, delay: run ? 0.15 : 0 }}
          />
        </svg>
        <span className="tabular absolute inset-0 flex items-center justify-center text-ui font-semibold text-ink">
          <AnimatedNumber value={value} format={percent} animateIn={animate} delay={0.15} />
        </span>
      </div>
      <div className="min-w-0 flex-1">
        <p className="flex flex-wrap items-center gap-2 text-ui font-semibold text-ink">
          Confidence
          <span className={clsx("rounded-full px-2 py-0.5 text-cap font-semibold", BAND_STYLE[band].chip)}>{band}</span>
          <Hint label="About confidence" align="end">
            <strong>The model&apos;s probability for the answer it gave</strong>:{" "}
            {calibration?.definition ? `${calibration.definition}.` : DEFAULT_DEFINITION} It is a model probability, not a
            clinical certainty.
            {bin ? (
              <span className="mt-2 block">
                Test answers between {percent(bin.lower)} and {percent(bin.upper)} were right {formatRate(bin.accuracy)} of
                the time ({bin.photos.toLocaleString("en-US")} photos). Source: {calibration?.source}.
              </span>
            ) : null}
          </Hint>
        </p>
        {sentence ? <p className="mt-1 text-cap text-ink-2">{sentence}</p> : null}
      </div>
    </div>
  );
}
