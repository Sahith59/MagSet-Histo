import clsx from "clsx";
import type { ModelCard } from "@/lib/api";
import { formatRate, toPercent } from "@/lib/format";
import { FINAL_LABELS, SHORT_NAMES } from "@/lib/labels";

const GRID = [0, 25, 50, 75, 100];

export function RecallChart({ recall }: { recall: ModelCard["evaluation"]["per_class_recall"] }) {
  return (
    <figure>
      <div className="relative">
        <div aria-hidden="true" className="pointer-events-none absolute inset-y-0 right-16 left-24">
          {GRID.map((tick) => (
            <span
              key={tick}
              className={clsx("absolute inset-y-0 w-px", tick === 0 ? "bg-rule-strong" : "bg-rule")}
              style={{ left: `${tick}%` }}
            />
          ))}
        </div>
        <ul aria-label="Per-class recall" className="relative flex flex-col gap-2.5 py-1">
          {FINAL_LABELS.map((label) => {
            const value = toPercent(recall[label]);
            return (
              <li key={label} className="grid grid-cols-[6rem_minmax(0,1fr)_4rem] items-center text-ui">
                <span className="font-semibold text-ink">{SHORT_NAMES[label]}</span>
                <span className="relative h-4">
                  <span
                    className={clsx(
                      "absolute inset-y-0 left-0 rounded-r-[3px]",
                      label === "benign" ? "bg-benign" : "bg-malignant",
                    )}
                    style={{ width: `${Math.min(100, Math.max(0, value))}%` }}
                  />
                </span>
                <span className="tabular pl-2 text-right text-ink">{formatRate(recall[label])}</span>
              </li>
            );
          })}
        </ul>
        <div aria-hidden="true" className="tabular relative mt-1 mr-16 ml-24 h-4 text-cap text-ink-3">
          {GRID.map((tick) => (
            <span key={tick} className="absolute -translate-x-1/2" style={{ left: `${tick}%` }}>
              {tick}
            </span>
          ))}
        </div>
      </div>
      <figcaption className="mt-2 text-cap text-ink-2">
        Recall: of the test photos that truly belong to each class, the percentage the model labelled as that class.
      </figcaption>
    </figure>
  );
}
