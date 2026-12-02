"use client";

import clsx from "clsx";
import { LayoutGroup, motion } from "framer-motion";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { SlideMark } from "@/components/ui/misc";
import { SPRING } from "@/lib/motion";
import { useWorkspace } from "@/lib/store/workspace";
import { ApiIndicator } from "./api-indicator";
import { ThemeToggle } from "./theme-toggle";

const NAV = [
  { href: "/", label: "Analyze" },
  { href: "/history", label: "History" },
  { href: "/models", label: "Models" },
  { href: "/method", label: "Method" },
] as const;

function isActive(pathname: string, href: string): boolean {
  return href === "/" ? pathname === "/" : pathname.startsWith(href);
}

export function AppHeader() {
  const pathname = usePathname();
  const historyCount = useWorkspace((s) => s.history.length);

  return (
    <header className="sticky top-0 z-30 border-b border-rule/80 bg-[color-mix(in_oklab,var(--paper)_82%,transparent)] backdrop-blur-xl backdrop-saturate-150 print:hidden">
      <div className="mx-auto flex h-16 max-w-[1680px] items-center gap-3 px-4 md:gap-6 md:px-8">
        <Link href="/" className="flex shrink-0 items-center gap-2.5 rounded-[10px] pr-1 text-ink">
          <SlideMark className="drop-shadow-[0_2px_4px_rgb(37_80_224/0.3)]" />
          <span className="hidden flex-col leading-none lg:flex">
            <span className="text-body font-semibold tracking-[-0.015em]">BreakHis Workbench</span>
            <span className="mt-1 text-[12px] font-medium text-ink-3">Two-step breast tissue classifier</span>
          </span>
        </Link>
        <nav aria-label="Main" className="min-w-0 overflow-x-auto">
          <LayoutGroup id="main-nav">
            <ul className="flex items-center gap-0.5 rounded-[12px] bg-sunken p-[3px] shadow-track">
              {NAV.map((item) => {
                const active = isActive(pathname, item.href);
                return (
                  <li key={item.href} className="relative flex">
                    {active ? (
                      <motion.span
                        layoutId="nav-thumb"
                        layoutDependency={pathname}
                        aria-hidden="true"
                        transition={SPRING.snappy}
                        className="absolute inset-0 rounded-[9px] bg-surface shadow-[var(--bevel),0_0_0_1px_rgb(21_27_43/0.07),0_1px_2px_rgb(21_27_43/0.1),0_3px_8px_-3px_rgb(21_27_43/0.14)]"
                      />
                    ) : null}
                    <Link
                      href={item.href}
                      aria-current={active ? "page" : undefined}
                      className={clsx(
                        "relative flex h-8 items-center gap-1.5 rounded-[9px] px-3 text-ui font-semibold transition-colors duration-150",
                        active ? "text-ink" : "text-ink-2 hover:text-ink",
                      )}
                    >
                      {item.label}
                      {item.href === "/history" && historyCount > 0 ? (
                        <span
                          className={clsx(
                            "tabular min-w-5 rounded-full px-1.5 text-center text-[12px] leading-[18px] font-semibold",
                            active ? "bg-accent text-on-accent" : "bg-surface text-ink-2 shadow-[0_0_0_1px_var(--rule)]",
                          )}
                        >
                          {historyCount}
                        </span>
                      ) : null}
                    </Link>
                  </li>
                );
              })}
            </ul>
          </LayoutGroup>
        </nav>
        <div className="ml-auto flex items-center gap-2">
          <span className="hidden items-center gap-1.5 rounded-full bg-malignant-wash px-2.5 py-1 text-[12px] font-semibold text-malignant md:inline-flex">
            <span aria-hidden="true" className="size-1.5 rounded-full bg-malignant" />
            Research use only
          </span>
          <ApiIndicator />
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}
