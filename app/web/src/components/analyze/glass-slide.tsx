import clsx from "clsx";
import type { ReactNode } from "react";

/** A photo presented as a lit glass slide: a specular edge, a faint top sheen and a cast shadow on the stage. */
export function GlassSlide({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div
      className={clsx(
        "relative size-full overflow-hidden rounded-[6px]",
        "shadow-[0_0_0_1px_rgb(255_255_255/0.14),0_1px_0_1px_rgb(0_0_0/0.4),0_24px_48px_-16px_rgb(0_0_0/0.75),0_8px_16px_-8px_rgb(0_0_0/0.5)]",
        className,
      )}
    >
      {children}
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 rounded-[6px] bg-[linear-gradient(160deg,rgb(255_255_255/0.16)_0%,rgb(255_255_255/0.04)_22%,transparent_40%)] shadow-[inset_0_1px_0_rgb(255_255_255/0.35),inset_0_0_0_1px_rgb(255_255_255/0.08)]"
      />
    </div>
  );
}
