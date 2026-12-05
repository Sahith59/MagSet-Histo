"use client";

import clsx from "clsx";
import { motion } from "framer-motion";
import { useId, type ReactNode } from "react";
import { SPRING } from "@/lib/motion";

interface SwitchProps {
  label: string;
  description?: ReactNode;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
  hint?: ReactNode;
}

/** A checkbox with role="switch": sunken track, raised knob on a spring. */
export function Switch({ label, description, checked, disabled, onChange, hint }: SwitchProps) {
  const id = useId();
  return (
    <div className={clsx("flex items-start justify-between gap-3", disabled && "opacity-60")}>
      <div className="min-w-0">
        <label htmlFor={id} className="flex items-center gap-1.5 text-ui font-semibold text-ink">
          {label}
        </label>
        {description ? (
          <p id={`${id}-desc`} className="mt-0.5 text-cap text-ink-3">
            {description}
          </p>
        ) : null}
      </div>
      <div className="flex shrink-0 items-center gap-1.5">
        {hint}
        <span className="relative inline-flex">
          <input
            id={id}
            type="checkbox"
            role="switch"
            aria-describedby={description ? `${id}-desc` : undefined}
            checked={checked}
            disabled={disabled}
            onChange={(event) => onChange(event.target.checked)}
            className="peer absolute inset-0 z-10 m-0 cursor-pointer opacity-0 disabled:cursor-not-allowed"
          />
          <span
            aria-hidden="true"
            className={clsx(
              "flex h-6 w-10 items-center rounded-full p-0.5 shadow-track transition-colors duration-200",
              "peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-accent",
              checked ? "justify-end bg-accent" : "justify-start bg-sunken",
            )}
          >
            <motion.span
              layout
              layoutDependency={checked}
              transition={SPRING.snappy}
              className="block size-5 rounded-full bg-white shadow-[inset_0_-1px_0_rgb(21_27_43/0.08),0_1px_2px_rgb(21_27_43/0.25),0_2px_6px_-1px_rgb(21_27_43/0.2)]"
            />
          </span>
        </span>
      </div>
    </div>
  );
}
