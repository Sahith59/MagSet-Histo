import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import { Instrument_Sans, Instrument_Serif } from "next/font/google";
import { AppHeader } from "@/components/shell/app-header";
import { ConnectionBanner } from "@/components/shell/connection-banner";
import { Providers } from "@/components/shell/providers";
import { THEME_SCRIPT } from "@/lib/theme";
import "./globals.css";

const sans = Instrument_Sans({
  subsets: ["latin"],
  variable: "--font-instrument-sans",
  display: "swap",
});

const serif = Instrument_Serif({
  subsets: ["latin"],
  weight: "400",
  variable: "--font-instrument-serif",
  display: "swap",
});

export const metadata: Metadata = {
  title: { default: "BreakHis Workbench", template: "%s | BreakHis Workbench" },
  description:
    "Research workbench for the two-step BreakHis photo classifier. Research use only. Not for clinical diagnosis.",
  robots: { index: false, follow: false },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f3f5f8" },
    { media: "(prefers-color-scheme: dark)", color: "#f3f5f8" },
  ],
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en" data-theme="light" suppressHydrationWarning className={`${sans.variable} ${serif.variable}`}>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="flex min-h-dvh flex-col">
        <a
          href="#main"
          className="sr-only z-50 rounded-ctl bg-accent px-3 py-2 text-ui font-semibold text-on-accent focus:not-sr-only focus:fixed focus:top-2 focus:left-2"
        >
          Skip to main content
        </a>
        <Providers>
          <AppHeader />
          <ConnectionBanner />
          <main id="main" tabIndex={-1} className="flex flex-1 flex-col outline-none">
            {children}
          </main>
          <footer className="mt-8 border-t border-rule bg-surface/60 print:hidden">
            <div className="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-x-6 gap-y-1 px-4 py-4 md:px-8">
              <p className="flex items-center gap-2 text-ui font-semibold text-ink">
                <span aria-hidden="true" className="size-1.5 rounded-full bg-malignant" />
                Research use only. Not for clinical diagnosis.
              </p>
              <p className="text-cap text-ink-3">
                BreakHis two-step photo classifier. Outputs are model scores from one photo, not a pathology report.
              </p>
            </div>
          </footer>
        </Providers>
      </body>
    </html>
  );
}
