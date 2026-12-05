"use client";

import clsx from "clsx";
import { AnimatePresence, LayoutGroup, motion } from "framer-motion";
import { useId, type ReactNode } from "react";
import { DURATION, EASE_OUT, SPRING } from "@/lib/motion";

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  disabled?: boolean;
  /** One line shown under the control while this option is selected. */
  description?: string;
}

interface SegmentedProps<T extends string> {
  legend: string;
  legendHidden?: boolean;
  options: readonly SegmentOption<T>[];
  value: T;
  onChange: (value: T) => void;
  size?: "sm" | "md";
  className?: string;
  hint?: ReactNode;
  stretch?: boolean;
  describe?: boolean;
}

/**
 * Native radios styled as a sunken track with a raised thumb that slides to the selection on a spring.
 * Arrow keys and screen readers work through the radios; the selected option's definition sits underneath.
 */
export function Segmented<T extends string>({
  legend,
  legendHidden,
  options,
  value,
  onChange,
  size = "md",
  className,
  hint,
  stretch,
  describe = true,
}: SegmentedProps<T>) {
  const name = useId();
  const selected = options.find((o) => o.value === value);
  const descriptionId = `${name}-desc`;
  return (
    <fieldset className={clsx("min-w-0", className)} aria-describedby={describe && selected?.description ? descriptionId : undefined}>
      <legend className={clsx(legendHidden ? "sr-only" : "mb-1.5 flex items-center gap-1.5 text-cap font-semibold text-ink-2")}>
        {legend}
        {hint && !legendHidden ? hint : null}
      </legend>
      <LayoutGroup id={name}>
        <div
          className={clsx(
            "relative max-w-full rounded-[10px] bg-sunken p-[3px] shadow-track",
            stretch ? "flex w-full" : "inline-flex",
          )}
        >
          {options.map((option) => {
            const checked = option.value === value;
            return (
              <label
                key={option.value}
                className={clsx(
                  "relative z-0 flex min-w-0 items-center justify-center rounded-[7px] font-semibold whitespace-nowrap",
                  "transition-colors duration-150 ease-out",
                  "has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-1 has-[:focus-visible]:outline-accent",
                  size === "sm" ? "h-7 px-2.5 text-cap" : "h-8 px-3.5 text-ui",
                  stretch && "flex-1",
                  checked ? "text-ink" : "text-ink-2 hover:text-ink",
                  option.disabled && "pointer-events-none opacity-45",
                )}
              >
                {checked ? (
                  <motion.span
                    layoutId="thumb"
                    layoutDependency={value}
                    aria-hidden="true"
                    transition={SPRING.snappy}
                    className="absolute inset-0 -z-10 rounded-[7px] bg-surface shadow-[var(--bevel),0_0_0_1px_rgb(21_27_43/0.08),0_1px_2px_rgb(21_27_43/0.1),0_2px_6px_-2px_rgb(21_27_43/0.12)]"
                  />
                ) : null}
                <input
                  type="radio"
                  className="sr-only"
                  name={name}
                  value={option.value}
                  checked={checked}
                  disabled={option.disabled}
                  onChange={() => onChange(option.value)}
                />
                <span className="truncate">{option.label}</span>
              </label>
            );
          })}
        </div>
      </LayoutGroup>
      {describe && selected?.description ? (
        <div className="relative mt-1.5 min-h-[18px]">
          <AnimatePresence mode="wait" initial={false}>
            <motion.p
              key={selected.value}
              id={descriptionId}
              initial={{ opacity: 0, y: 3 }}
              animate={{ opacity: 1, y: 0, transition: { duration: DURATION.fast, ease: EASE_OUT } }}
              exit={{ opacity: 0, transition: { duration: DURATION.instant } }}
              className="text-cap text-ink-3"
            >
              {selected.description}
            </motion.p>
          </AnimatePresence>
        </div>
      ) : null}
    </fieldset>
  );
}
