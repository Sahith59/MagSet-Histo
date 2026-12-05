"use client";

import clsx from "clsx";
import { motion, type Variants } from "framer-motion";
import { AlertTriangle, ChevronDown, FileJson, Printer } from "lucide-react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Hint } from "@/components/ui/hint";
import { LabelTag, MockTag, ResearchNotice } from "@/components/ui/misc";
import type { ApiMode, ModelCard, PredictResult } from "@/lib/api";
import { downloadText } from "@/lib/browser";
import { explainDecision, splitCropWarning } from "@/lib/decision";
import { formatClock, formatMs, formatProb, shortId } from "@/lib/format";
import { methodName } from "@/lib/labels";
import { EASE_OUT, STAGGER } from "@/lib/motion";
import { ClassContextNote } from "./class-context-note";
import { ConfidenceMeter } from "./confidence-meter";
import { ProbabilityRuler } from "./probability-ruler";
import { SubtypeBars } from "./subtype-bars";

interface DecisionPanelProps {
  result: PredictResult;
  card: ModelCard | undefined;
  source: ApiMode;
  onPrint?: () => void;
  animate?: boolean;
}

const reveal: Variants = {
  hidden: { opacity: 0, y: 10 },
  shown: { opacity: 1, y: 0, transition: { duration: 0.36, ease: EASE_OUT } },
};

function Reveal({ children, className, animate }: { children: ReactNode; className?: string; animate: boolean }) {
  if (!animate) return <div className={className}>{children}</div>;
  return (
    <motion.div variants={reveal} className={className}>
      {children}
    </motion.div>
  );
}

function StepNode({ index, active }: { index: number; active: boolean }) {
  return (
    <span
      aria-hidden="true"
      className={clsx(
        "tabular relative z-10 flex size-7 shrink-0 items-center justify-center rounded-[9px] text-cap font-bold",
        active ? "key text-ink" : "bg-sunken text-ink-3 shadow-track",
      )}
    >
      {index}
    </span>
  );
}

function LabelStatus({ label }: { label: "benign" | "malignant" }) {
  return (
    <span
      className={clsx(
        "inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-cap font-semibold",
        label === "benign" ? "bg-benign-wash text-benign" : "bg-malignant-wash text-malignant",
      )}
    >
      <span
        aria-hidden="true"
        className={clsx("size-1.5", label === "benign" ? "rounded-full bg-benign" : "rotate-45 rounded-[1px] bg-malignant")}
      />
      {label === "benign" ? "Benign" : "Malignant"}
    </span>
  );
}

function Step1({ result, animate }: { result: PredictResult; animate: boolean }) {
  const { label, p_malignant, threshold } = result.step1;
  return (
    <section aria-labelledby="step1-title" className="relative rounded-[14px] bg-surface p-4 shadow-[var(--bevel),0_0_0_1px_var(--rule),0_4px_12px_-8px_rgb(21_27_43/0.2)]">
      <div className="flex items-center gap-2.5">
        <StepNode index={1} active />
        <h3 id="step1-title" className="flex-1 text-ui font-semibold text-ink">
          Benign or malignant
        </h3>
        <LabelStatus label={label} />
      </div>
      <ProbabilityRuler p={p_malignant} threshold={threshold} animate={animate} />
      <p className="text-cap text-ink-2">
        <span className="font-semibold text-ink">P(malignant) {formatProb(p_malignant)}</span> is the model&apos;s score
        for malignant tissue; at {formatProb(threshold)} or above it counts as malignant.{" "}
        <Hint label="About the threshold" align="end">
          <strong>Threshold {formatProb(threshold)}.</strong> Set by the model on the server, not adjustable here. Scores at
          or above it are treated as malignant and go on to step 2.
        </Hint>
      </p>
    </section>
  );
}

function Step2({ result, animate }: { result: PredictResult; animate: boolean }) {
  const { applied, label, probabilities } = result.step2;
  return (
    <section
      aria-labelledby="step2-title"
      className={clsx(
        "relative rounded-[14px] p-4",
        applied
          ? "bg-surface shadow-[var(--bevel),0_0_0_1px_var(--rule),0_4px_12px_-8px_rgb(21_27_43/0.2)]"
          : "bg-surface-2 shadow-[inset_0_1px_3px_rgb(21_27_43/0.07),inset_0_0_0_1px_var(--rule)]",
      )}
    >
      <div className="flex items-center gap-2.5">
        <StepNode index={2} active={applied} />
        <h3 id="step2-title" className={clsx("flex-1 text-ui font-semibold", applied ? "text-ink" : "text-ink-2")}>
          Malignant subtype
        </h3>
        <span
          className={clsx(
            "rounded-full px-2 py-0.5 text-cap font-semibold",
            applied ? "bg-accent-wash text-accent-strong" : "bg-sunken text-ink-3 shadow-track",
          )}
        >
          {applied ? "Applied" : "Not applied"}
        </span>
      </div>
      <div className="mt-3.5">
        <SubtypeBars probabilities={probabilities} applied={applied} chosen={label} animate={animate} delay={0.35} />
      </div>
      <p className="mt-3 text-cap text-ink-2">
        {applied
          ? "How the estimate splits across the four carcinoma types, assuming the tissue is malignant. The four values add up to 1."
          : "Step 1 found benign tissue, so these subtype scores are not used. They are shown for transparency."}
      </p>
    </section>
  );
}

function Answer({ result, card, animate }: { result: PredictResult; card: ModelCard | undefined; animate: boolean }) {
  return (
    <section aria-labelledby="answer-title" className="px-5 pt-5">
      <h3 id="answer-title" className="sr-only">
        Answer
      </h3>
      <div className="flex items-center gap-2">
        <LabelTag label={result.final.label} short size="md" />
        <span className="text-cap text-ink-3">Five-category answer</span>
      </div>
      <p
        data-testid="final-label"
        className={clsx(
          "mt-2 font-serif text-[44px] leading-[1.02] tracking-[-0.01em]",
          result.final.label === "benign" ? "text-ink" : "text-ink",
        )}
      >
        {result.final.display}
      </p>
      <p className="mt-3 text-ui text-ink-2">{explainDecision(result)}</p>
      {typeof result.final.confidence === "number" ? (
        <ConfidenceMeter confidence={result.final.confidence} card={card} animate={animate} />
      ) : null}
      <ClassContextNote card={card} label={result.final.label} />
    </section>
  );
}

function MetaList({ result, card }: { result: PredictResult; card: ModelCard | undefined }) {
  const method = result.heatmaps[0]?.method ?? null;
  const rows: [string, string][] = [
    ["Model", card?.name ?? result.model_id],
    ["Heatmap", methodName(method)],
    ["Time", `${formatMs(result.timing_ms.total)} total`],
    ["Encode", formatMs(result.timing_ms.encode)],
    ["Grad-CAM", result.timing_ms.explain > 0 ? formatMs(result.timing_ms.explain) : "Not computed"],
    ["Photo", `${result.image.width} × ${result.image.height} px`],
    ["Analyzed", formatClock(result.created_at)],
    ["Result", shortId(result.id)],
  ];
  return (
    <dl className="tabular grid grid-cols-[auto_minmax(0,1fr)] gap-x-6 gap-y-1.5 pt-3 text-ui">
      {rows.map(([term, value]) => (
        <div key={term} className="contents">
          <dt className="text-ink-3">{term}</dt>
          <dd className="truncate text-right text-ink" title={value}>
            {value}
          </dd>
        </div>
      ))}
    </dl>
  );
}

export function DecisionPanel({ result, card, source, onPrint, animate = true }: DecisionPanelProps) {
  function downloadJson() {
    const base = result.filename.replace(/\.[^.]+$/, "");
    downloadText(`${base}-${shortId(result.id)}.json`, JSON.stringify({ source, ...result }, null, 2), "application/json");
  }

  const warnings = splitCropWarning(result.warnings);
  const listed = result.heatmaps.length > 0 ? warnings.others : result.warnings;

  return (
    <motion.section
      aria-label="Decision"
      data-testid="decision-panel"
      className="flex flex-col"
      initial={animate ? "hidden" : false}
      animate="shown"
      transition={{ staggerChildren: STAGGER * 1.6 }}
    >
      <header className="flex items-center justify-between gap-2 border-b border-rule px-5 py-3.5">
        <h2 className="truncate text-ui font-semibold text-ink-2" title={result.filename}>
          {result.filename}
        </h2>
        {source === "mock" ? <MockTag className="shrink-0" /> : null}
      </header>
      <Reveal animate={animate}>
        <Answer result={result} card={card} animate={animate} />
      </Reveal>
      <div className="px-5 pt-5 pb-1">
        <p className="mb-2.5 text-cap font-semibold text-ink-3">How it was decided</p>
        <div className="relative flex flex-col gap-2.5">
          <span aria-hidden="true" className="absolute top-8 bottom-8 left-[29px] w-0.5 rounded-full bg-rule" />
          <Reveal animate={animate}>
            <Step1 result={result} animate={animate} />
          </Reveal>
          <Reveal animate={animate}>
            <Step2 result={result} animate={animate} />
          </Reveal>
        </div>
      </div>
      {listed.length > 0 ? (
        <Reveal animate={animate}>
          <section aria-label="Warnings" className="px-5 pt-4">
            <ul className="flex flex-col gap-1.5">
              {listed.map((warning) => (
                <li
                  key={warning}
                  className="flex gap-2 rounded-[10px] bg-caution-wash px-3 py-2 text-cap text-caution shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--caution)_20%,transparent)]"
                >
                  <AlertTriangle aria-hidden="true" size={15} className="mt-px shrink-0" />
                  <span>{warning}</span>
                </li>
              ))}
            </ul>
          </section>
        </Reveal>
      ) : null}
      <Reveal animate={animate} className="px-5 pt-5">
        <div className="flex flex-wrap items-center gap-2">
          <Button icon={<Printer size={16} />} onClick={onPrint} disabled={!onPrint}>
            Print report
          </Button>
          <Button variant="ghost" icon={<FileJson size={16} />} onClick={downloadJson}>
            Download JSON
          </Button>
        </div>
        <details className="group mt-4 rounded-[12px] bg-surface-2 px-3.5 py-2.5 shadow-[inset_0_0_0_1px_var(--rule)]">
          <summary className="flex list-none items-center justify-between text-cap font-semibold text-ink-2 [&::-webkit-details-marker]:hidden">
            Run details
            <ChevronDown aria-hidden="true" size={15} className="transition-transform duration-200 group-open:rotate-180" />
          </summary>
          <section aria-label="Run details">
            <MetaList result={result} card={card} />
          </section>
        </details>
      </Reveal>
      <footer className="mt-5 border-t border-rule bg-surface-2 px-5 py-3.5">
        <ResearchNotice />
      </footer>
    </motion.section>
  );
}
