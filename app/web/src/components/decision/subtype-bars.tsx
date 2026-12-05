"use client";

import clsx from "clsx";
import { motion } from "framer-motion";
import { AnimatedNumber } from "@/components/ui/animated-number";
import { formatProb } from "@/lib/format";
import { SHORT_NAMES, SUBTYPES, type Subtype } from "@/lib/labels";
import { SPRING, STAGGER } from "@/lib/motion";

interface SubtypeBarsProps {
  probabilities: Record<Subtype, number>;
  applied: boolean;
  chosen: Subtype | null;
  animate?: boolean;
  delay?: number;
}

export function SubtypeBars({ probabilities, applied, chosen, animate = true, delay = 0 }: SubtypeBarsProps) {
  return (
    <ul
      aria-label={applied ? "Subtype probabilities, assuming malignant" : "Subtype probabilities, not used"}
      className="flex flex-col gap-2.5"
    >
      {SUBTYPES.map((subtype, index) => {
        const p = Math.min(1, Math.max(0, probabilities[subtype]));
        const isChosen = applied && subtype === chosen;
        return (
          <li
            key={subtype}
            data-testid={`subtype-row-${subtype}`}
            className={clsx(
              "grid grid-cols-[5.25rem_minmax(0,1fr)_2.75rem] items-center gap-3 text-ui",
              isChosen ? "font-semibold text-ink" : applied ? "text-ink-2" : "text-ink-3",
            )}
          >
            <span className="flex items-center gap-1.5 truncate">
              {isChosen ? <span aria-hidden="true" className="size-1.5 shrink-0 rotate-45 rounded-[1px] bg-malignant" /> : null}
              {SHORT_NAMES[subtype]}
              {isChosen ? <span className="sr-only"> (chosen)</span> : null}
            </span>
            <span className="relative h-2.5 overflow-hidden rounded-full bg-sunken shadow-track">
              <motion.span
                className={clsx(
                  "absolute inset-y-0 left-0 w-full origin-left rounded-full",
                  !applied && "hatch bg-[color-mix(in_oklab,var(--ink-3)_28%,transparent)]",
                  applied &&
                    (isChosen
                      ? "bg-[linear-gradient(180deg,color-mix(in_oklab,var(--malignant)_82%,white),var(--malignant))] shadow-[inset_0_1px_0_rgb(255_255_255/0.3)]"
                      : "bg-[color-mix(in_oklab,var(--malignant)_38%,transparent)]"),
                )}
                initial={animate ? { scaleX: 0 } : false}
                animate={{ scaleX: p }}
                transition={{ ...SPRING.gentle, delay: delay + index * STAGGER }}
              />
            </span>
            <span className="tabular text-right">
              <AnimatedNumber value={p} format={formatProb} animateIn={animate} delay={delay + index * STAGGER} />
            </span>
          </li>
        );
      })}
    </ul>
  );
}
