import clsx from "clsx";
import type { ButtonHTMLAttributes, ReactNode } from "react";

type Variant = "primary" | "secondary" | "ghost" | "danger";
type Size = "sm" | "md" | "lg";

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
  icon?: ReactNode;
}

/** Tactile keys: a top-lit face, a bevel and a bottom edge; pressing moves the key down and flattens the edge. */
const VARIANTS: Record<Variant, string> = {
  primary: clsx(
    "text-on-accent [background:var(--accent-face)] shadow-accent [text-shadow:0_1px_0_rgb(0_0_0/0.18)] dark:[text-shadow:none]",
    "hover:brightness-[1.06] active:brightness-95 active:shadow-[inset_0_1px_2px_rgb(0_0_0/0.25),0_0_0_1px_var(--accent-strong)]",
    "disabled:[background:var(--sunken)] disabled:text-ink-3 disabled:shadow-[0_0_0_1px_var(--rule)] disabled:[text-shadow:none]",
  ),
  secondary: clsx(
    "key text-ink hover:[background:var(--surface)] hover:shadow-[var(--bevel),var(--key-shadow),0_4px_10px_-4px_rgb(21_27_43/0.18)]",
    "active:shadow-[inset_0_1px_2px_rgb(21_27_43/0.14),0_0_0_1px_rgb(21_27_43/0.12)]",
    "disabled:text-ink-3 disabled:shadow-[0_0_0_1px_var(--rule)] disabled:[background:var(--surface-2)]",
  ),
  ghost: "text-ink-2 hover:bg-sunken hover:text-ink active:bg-[color-mix(in_oklab,var(--sunken)_70%,var(--rule))] disabled:text-ink-3",
  danger: clsx(
    "key text-danger hover:shadow-[var(--bevel),0_0_0_1px_color-mix(in_oklab,var(--danger)_45%,transparent),0_4px_10px_-4px_rgb(180_35_24/0.25)]",
    "active:shadow-[inset_0_1px_2px_rgb(21_27_43/0.14),0_0_0_1px_var(--danger)] disabled:text-ink-3",
  ),
};

const SIZES: Record<Size, string> = {
  sm: "h-8 px-3 text-ui gap-1.5 rounded-[8px]",
  md: "h-10 px-4 text-ui gap-2 rounded-ctl",
  lg: "h-12 px-5 text-body gap-2.5 rounded-[12px]",
};

export function Button({ variant = "secondary", size = "md", icon, className, children, type, ...rest }: ButtonProps) {
  return (
    <button
      type={type ?? "button"}
      className={clsx(
        "relative inline-flex shrink-0 select-none items-center justify-center font-semibold whitespace-nowrap",
        "transition-[transform,box-shadow,filter,background-color,color] duration-150 ease-out",
        "active:translate-y-px disabled:active:translate-y-0 disabled:cursor-not-allowed",
        VARIANTS[variant],
        SIZES[size],
        className,
      )}
      {...rest}
    >
      {icon ? <span aria-hidden="true" className="-ml-0.5 flex">{icon}</span> : null}
      {children}
    </button>
  );
}

interface IconButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  label: string;
  size?: "sm" | "md";
  tone?: "plain" | "key";
}

export function IconButton({ label, size = "md", tone = "plain", className, children, type, ...rest }: IconButtonProps) {
  return (
    <button
      type={type ?? "button"}
      aria-label={label}
      title={label}
      className={clsx(
        "inline-flex shrink-0 items-center justify-center text-ink-2 transition-[background-color,color,transform,box-shadow] duration-150 ease-out",
        "hover:text-ink active:translate-y-px disabled:text-ink-3 disabled:opacity-60 disabled:active:translate-y-0",
        tone === "key" ? "key rounded-[8px]" : "rounded-[8px] hover:bg-sunken disabled:hover:bg-transparent",
        size === "sm" ? "size-8" : "size-10",
        className,
      )}
      {...rest}
    >
      <span aria-hidden="true" className="flex">
        {children}
      </span>
    </button>
  );
}
