import type { ModelCard, PredictResult } from "@/lib/api";
import { calibrationSentence, classContext, confidenceBand, cropNote, splitCropWarning } from "@/lib/decision";
import { formatDateTime, formatF1, formatMs, formatProb, formatRate, formatSd } from "@/lib/format";
import type { HistoryEntry } from "@/lib/history";
import { CLASS_NAMES, SHORT_NAMES, SUBTYPES, TARGET_NAMES, methodName, type HeatmapTarget } from "@/lib/labels";

interface ReportPageProps {
  entry: HistoryEntry;
  result: PredictResult | null;
  card: ModelCard | undefined;
  overlay: string | null;
  overlayTarget: string | null;
}

const NOTICE = "Research use only. Not for clinical diagnosis.";

function Field({ term, value }: { term: string; value: string }) {
  return (
    <div className="contents">
      <dt className="text-[#4f5a56]">{term}</dt>
      <dd className="text-black">{value}</dd>
    </div>
  );
}

function Images({ result, card, overlay, overlayTarget }: Pick<ReportPageProps, "result" | "card" | "overlay" | "overlayTarget">) {
  if (!result) {
    return (
      <p className="mt-4 border border-[#b5bcb8] p-3 text-[12px]">
        The photo and heatmap are no longer held in this session or by the API (results expire after 30 minutes).
        The numbers below come from the saved history row.
      </p>
    );
  }
  const targetName = overlayTarget ? TARGET_NAMES[overlayTarget as HeatmapTarget] ?? overlayTarget : null;
  return (
    <div className="mt-4 grid grid-cols-2 gap-3">
      <figure>
        {/* eslint-disable-next-line @next/next/no-img-element -- data URL for print */}
        <img src={result.image.preview} alt="Microscope photo" className="w-full border border-[#b5bcb8]" />
        <figcaption className="mt-1 text-[10px] text-[#4f5a56]">
          Photo, {result.image.width} × {result.image.height} px
        </figcaption>
      </figure>
      <figure>
        {overlay ? (
          // eslint-disable-next-line @next/next/no-img-element -- composited data URL for print
          <img src={overlay} alt="Photo with Grad-CAM heatmap" className="w-full border border-[#b5bcb8]" />
        ) : (
          <div className="flex aspect-[700/460] items-center justify-center border border-[#b5bcb8] text-[11px]">
            No heatmap was computed
          </div>
        )}
        <figcaption className="mt-1 text-[10px] text-[#4f5a56]">
          {targetName ? `${methodName(result.heatmaps[0]?.method)} for the ${targetName.toLowerCase()} answer. ` : ""}
          Shows where the model drew evidence, not an outline of tumour.
          {overlay && cropNote(result.warnings, card) ? ` ${cropNote(result.warnings, card)}` : ""}
        </figcaption>
      </figure>
    </div>
  );
}

export function ReportPage({ entry, result, card, overlay, overlayTarget }: ReportPageProps) {
  const context = classContext(card, entry.finalLabel);
  const shownCrop = Boolean(overlay && result && cropNote(result.warnings, card));
  const warnings = shownCrop ? splitCropWarning(entry.warnings).others : entry.warnings;
  return (
    <article className="mx-auto max-w-[190mm] bg-white font-sans text-[12px] leading-[1.45] text-black">
      <header className="flex items-start justify-between gap-6 border-b-2 border-black pb-2">
        <div>
          <p className="text-[11px] font-semibold text-[#4f5a56]">BreakHis Workbench research report</p>
          <h1 className="mt-0.5 font-serif text-[22px] leading-tight font-medium break-all">{entry.filename}</h1>
        </div>
        <p className="shrink-0 border-2 border-black px-2 py-1 text-[12px] font-bold">{NOTICE}</p>
      </header>

      <dl className="mt-3 grid grid-cols-[auto_1fr_auto_1fr] gap-x-4 gap-y-0.5 text-[11px]">
        <Field term="Analyzed" value={formatDateTime(entry.createdAt)} />
        <Field term="Model" value={card?.name ?? entry.modelName} />
        <Field term="Result ID" value={entry.id} />
        <Field term="Heatmap" value={methodName(entry.method)} />
        <Field term="Source" value={entry.source === "mock" ? "Mock data (no model run)" : "Live API"} />
        <Field term="Time" value={formatMs(entry.totalMs)} />
      </dl>

      <Images result={result} card={card} overlay={overlay} overlayTarget={overlayTarget} />

      <section className="mt-4 grid grid-cols-2 gap-6">
        <div>
          <h2 className="text-[13px] font-bold">Step 1. Benign or malignant</h2>
          <p className="mt-1">
            P(malignant) <strong>{formatProb(entry.pMalignant)}</strong> against a threshold of{" "}
            {formatProb(entry.threshold)}: <strong>{entry.step1Label === "benign" ? "benign" : "malignant"}</strong>.
          </p>
          <h2 className="mt-3 text-[13px] font-bold">
            Step 2. Malignant subtype ({entry.step2Applied ? "applied" : "not applied"})
          </h2>
          <table className="mt-1 w-full border-collapse text-[11px]">
            <tbody>
              {SUBTYPES.map((s) => (
                <tr key={s} className="border-b border-[#d3d8d5]">
                  <td className="py-0.5">{SHORT_NAMES[s]}</td>
                  <td className="py-0.5 text-right tabular-nums">{formatProb(entry.probabilities[s])}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-1 text-[10px] text-[#4f5a56]">
            Conditional on malignant; the four values add up to 1.
            {entry.step2Applied ? "" : " Not used, because step 1 found benign tissue."}
          </p>
        </div>
        <div>
          <h2 className="text-[13px] font-bold">Answer</h2>
          <p className="mt-1 font-serif text-[26px] leading-tight font-medium">{CLASS_NAMES[entry.finalLabel]}</p>
          {entry.confidence !== null && entry.confidence !== undefined ? (
            <p data-testid="report-confidence" className="mt-1 text-[11px]">
              Confidence <strong>{Math.round(entry.confidence * 100)}%</strong> ({confidenceBand(entry.confidence).toLowerCase()}),
              the model&apos;s probability for this answer, not a clinical certainty.
              {calibrationSentence(card, entry.confidence) ? ` ${calibrationSentence(card, entry.confidence)}` : ""}
            </p>
          ) : null}
          {card ? (
            <>
              <h2 className="mt-3 text-[13px] font-bold">
                {context && context.kind !== "own" ? "Model card reference figures" : "Model card"} (test, mean of{" "}
                {card.evaluation.splits} patient splits)
              </h2>
              <dl className="mt-1 grid grid-cols-[1fr_auto] gap-x-4 text-[11px]">
                <Field term="Five-category accuracy" value={formatRate(card.evaluation.five_category_accuracy)} />
                <Field term="Binary accuracy" value={formatRate(card.evaluation.binary_accuracy)} />
                <Field term="Macro F1" value={formatF1(card.evaluation.macro_f1)} />
                <Field
                  term="SD of five-category over splits"
                  value={formatSd(card.evaluation.sd_five_category, card.evaluation.five_category_accuracy)}
                />
                {context ? <Field term={`Recall, ${SHORT_NAMES[entry.finalLabel].toLowerCase()}`} value={context.recall} /> : null}
              </dl>
              {context ? (
                <p data-testid="report-class-context" className="mt-1 text-[10px] text-[#4f5a56]">
                  {context.sentence}
                  {context.caveat ? <strong className="font-semibold text-black"> {context.caveat}</strong> : null} Model card:{" "}
                  <a href={context.cardHref} className="underline">
                    Workbench, Models, {card.name}
                  </a>
                  .
                </p>
              ) : null}
            </>
          ) : (
            <p className="mt-3 text-[11px] text-[#4f5a56]">Model card not available when this report was printed.</p>
          )}
        </div>
      </section>

      {warnings.length > 0 ? (
        <section className="mt-4">
          <h2 className="text-[13px] font-bold">Warnings</h2>
          <ul className="mt-1 list-disc pl-4 text-[11px]">
            {warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </section>
      ) : null}

      <footer className="mt-5 border-t-2 border-black pt-2 text-[11px]">
        <p className="font-bold">{NOTICE}</p>
        <p className="mt-0.5 text-[#4f5a56]">
          These are model scores for one photo from a research classifier trained and tested on BreakHis. They are not
          a pathology report and must not guide patient care.
        </p>
      </footer>
    </article>
  );
}
