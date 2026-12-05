"use client";

import { useEffect, useRef } from "react";
import { usePrint } from "@/lib/store/actions";
import { ReportPage } from "./report-page";

/** Renders the one-page report into #print-root, opens the print dialog, and clears afterwards. */
export function PrintHost() {
  const job = usePrint((s) => s.job);
  const setJob = usePrint((s) => s.setJob);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!job) return;
    let cancelled = false;
    const clear = () => setJob(null);
    window.addEventListener("afterprint", clear, { once: true });

    const images = Array.from(rootRef.current?.querySelectorAll("img") ?? []);
    void Promise.all(images.map((image) => image.decode().catch(() => undefined))).then(() => {
      if (!cancelled) window.print();
    });

    return () => {
      cancelled = true;
      window.removeEventListener("afterprint", clear);
    };
  }, [job, setJob]);

  return (
    <div id="print-root" ref={rootRef} data-testid="print-root" data-ready={job ? "true" : "false"}>
      {job ? <ReportPage {...job} /> : null}
    </div>
  );
}
