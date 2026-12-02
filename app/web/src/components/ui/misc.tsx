import clsx from "clsx";
import { AlertTriangle, Info, OctagonAlert } from "lucide-react";
import type { ReactNode } from "react";
import { CLASS_NAMES, SHORT_NAMES, type FinalLabel } from "@/lib/labels";

export function LabelTag({
  label,
  short,
  size = "sm",
  className,
}: {
  label: FinalLabel;
  short?: boolean;
  size?: "sm" | "md";
  className?: string;
}) {
  const benign = label === "benign";
  return (
    <span
      className={clsx(
        "inline-flex items-center gap-1.5 rounded-full font-semibold whitespace-nowrap",
        "shadow-[inset_0_0_0_1px_color-mix(in_oklab,currentColor_18%,transparent)]",
        size === "md" ? "px-2.5 py-1 text-ui" : "px-2 py-0.5 text-cap",
        benign ? "bg-benign-wash text-benign" : "bg-malignant-wash text-malignant",
        className,
      )}
    >
      <span
        aria-hidden="true"
        className={clsx("size-1.5 shrink-0", benign ? "rounded-full bg-benign" : "rotate-45 rounded-[1px] bg-malignant")}
      />
      {short ? SHORT_NAMES[label] : CLASS_NAMES[label]}
    </span>
  );
}

export function Spinner({ className }: { className?: string }) {
  return (
    <span
      aria-hidden="true"
      className={clsx(
        "inline-block size-3.5 shrink-0 animate-spin rounded-full border-2 border-current border-r-transparent motion-reduce:animate-none motion-reduce:border-r-current motion-reduce:opacity-60",
        className,
      )}
    />
  );
}

type Tone = "info" | "caution" | "danger";

const TONES: Record<Tone, { box: string; icon: ReactNode }> = {
  info: { box: "bg-surface text-ink shadow-e1", icon: <Info size={17} className="text-accent" /> },
  caution: {
    box: "bg-caution-wash text-caution shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--caution)_22%,transparent)]",
    icon: <AlertTriangle size={17} />,
  },
  danger: {
    box: "bg-danger-wash text-danger shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--danger)_22%,transparent)]",
    icon: <OctagonAlert size={17} />,
  },
};

export function Notice({
  tone = "info",
  title,
  children,
  role,
  className,
  actions,
}: {
  tone?: Tone;
  title?: ReactNode;
  children?: ReactNode;
  role?: "alert" | "status";
  className?: string;
  actions?: ReactNode;
}) {
  return (
    <div role={role} className={clsx("flex gap-3 rounded-[12px] px-4 py-3 text-ui", TONES[tone].box, className)}>
      <span aria-hidden="true" className="mt-px flex shrink-0">
        {TONES[tone].icon}
      </span>
      <div className="min-w-0 flex-1">
        {title ? <p className="font-semibold">{title}</p> : null}
        {children ? <div className={clsx(title && "mt-0.5", "text-ink-2 [&_strong]:text-ink")}>{children}</div> : null}
        {actions ? <div className="mt-3 flex flex-wrap gap-2">{actions}</div> : null}
      </div>
    </div>
  );
}

export function ResearchNotice({ className }: { className?: string }) {
  return (
    <p className={clsx("flex items-center gap-2 text-cap font-semibold text-ink-2", className)}>
      <span aria-hidden="true" className="size-1.5 shrink-0 rounded-full bg-malignant" />
      Research use only. Not for clinical diagnosis.
    </p>
  );
}

/** The product mark: a glass slide with a frosted label end and a stained section. */
export function SlideMark({ className }: { className?: string }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 32 32" className={clsx("size-8", className)}>
      <defs>
        <linearGradient id="mark-glass" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#3d66f0" />
          <stop offset="1" stopColor="#1b3fbf" />
        </linearGradient>
        <radialGradient id="mark-stain" cx="0.5" cy="0.45" r="0.6">
          <stop offset="0" stopColor="#f4a6c7" />
          <stop offset="0.6" stopColor="#c86aa6" />
          <stop offset="1" stopColor="#7d4b9e" />
        </radialGradient>
      </defs>
      <rect x="1" y="1" width="30" height="30" rx="8" fill="url(#mark-glass)" />
      <rect x="1.5" y="1.5" width="29" height="14" rx="7.5" fill="#ffffff" opacity="0.12" />
      <rect x="6" y="11" width="20" height="10" rx="2" fill="#ffffff" opacity="0.92" />
      <rect x="6" y="11" width="6" height="10" rx="2" fill="#dfe6fb" />
      <ellipse cx="19.5" cy="16" rx="4.2" ry="3.4" fill="url(#mark-stain)" />
    </svg>
  );
}

export function MockTag({ className, children = "Mock" }: { className?: string; children?: ReactNode }) {
  return (
    <span
      className={clsx(
        "inline-flex items-center rounded-full border border-dashed border-rule-strong bg-surface-2 px-2 text-cap font-semibold text-ink-2",
        className,
      )}
    >
      {children}
    </span>
  );
}

export function Card({
  as: Tag = "section",
  className,
  children,
  ...rest
}: {
  as?: "section" | "div" | "aside" | "article";
  className?: string;
  children: ReactNode;
} & Record<string, unknown>) {
  return (
    <Tag className={clsx("card", className)} {...rest}>
      {children}
    </Tag>
  );
}
