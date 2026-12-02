"use client";

import clsx from "clsx";
import { AnimatePresence, motion } from "framer-motion";
import { Info } from "lucide-react";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { DURATION, EASE_OUT } from "@/lib/motion";

interface HintProps {
  label: string;
  children: ReactNode;
  align?: "start" | "end";
  className?: string;
}

/** A small info button that opens a short explanation. Escape and outside clicks close it and return focus. */
export function Hint({ label, children, align = "start", className }: HintProps) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const root = useRef<HTMLSpanElement>(null);
  const button = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    function onPointer(event: PointerEvent) {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    }
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setOpen(false);
        button.current?.focus();
      }
    }
    document.addEventListener("pointerdown", onPointer);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onPointer);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <span ref={root} className={clsx("relative inline-flex align-middle", className)}>
      <button
        ref={button}
        type="button"
        aria-label={label}
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setOpen((v) => !v)}
        className={clsx(
          "relative inline-flex size-5 items-center justify-center rounded-full text-ink-3 transition-colors duration-150",
          "before:absolute before:-inset-2 before:content-[''] hover:text-accent",
          open && "text-accent",
        )}
      >
        <Info aria-hidden="true" size={15} strokeWidth={2} />
      </button>
      <AnimatePresence>
        {open ? (
          <motion.span
            id={id}
            role="note"
            initial={{ opacity: 0, y: -4, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1, transition: { duration: DURATION.fast, ease: EASE_OUT } }}
            exit={{ opacity: 0, scale: 0.98, transition: { duration: DURATION.instant } }}
            style={{ transformOrigin: align === "start" ? "top left" : "top right" }}
            className={clsx(
              "absolute top-full z-40 mt-2 block w-[min(20rem,80vw)] rounded-[12px] bg-surface p-3 text-left text-ui font-normal text-ink-2 shadow-e3",
              "[&_strong]:font-semibold [&_strong]:text-ink",
              align === "start" ? "-left-2" : "-right-2",
            )}
          >
            {children}
          </motion.span>
        ) : null}
      </AnimatePresence>
    </span>
  );
}
