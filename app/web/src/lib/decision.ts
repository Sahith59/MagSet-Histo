import type { ModelCard, PredictResult } from "@/lib/api";
import { formatProb, formatRate } from "@/lib/format";
import { SHORT_NAMES, topSubtype, type FinalLabel } from "@/lib/labels";

export function explainDecision(result: PredictResult): string {
  const p = formatProb(result.step1.p_malignant);
  const t = formatProb(result.step1.threshold);
  if (!result.step2.applied || result.step1.label === "benign") {
    return `Step 1 scored ${p}, below the ${t} threshold, so the photo is labelled benign and step 2 is not used.`;
  }
  const chosen = result.step2.label ?? topSubtype(result.step2.probabilities).label;
  const share = formatProb(result.step2.probabilities[chosen]);
  return `Step 1 scored ${p}, at or above the ${t} threshold, so step 2 ran and chose ${SHORT_NAMES[chosen].toLowerCase()} (${share} of the malignant estimate).`;
}

const INTERIM_PATTERN = /\binterim\b/i;
const REFERENCE_NOTE_PATTERN = /closest measured|not this exact|different arm|sibling|proxy for/i;
const NO_HELD_OUT_PATTERN = /no held-out estimate/i;
const REFERENCE_NAME_PATTERN =
  /closest measured (?:equivalent|model)\s*:\s*(?:the\s+)?(.+?)(?:\s*\(arm\s+[^)]*\))?\s*(?:,\s*not this exact[^.]*)?\.?\s*$/i;

export type EvaluationKind = "own" | "reference" | "interim";

export interface EvaluationSource {
  kind: EvaluationKind;
  /** Short name of the model the figures were measured on; null when they belong to this model. */
  referenceName: string | null;
  /** True when a card note says this exact model has no held-out estimate. */
  noHeldOutEstimate: boolean;
}

function shortReferenceName(phrase: string, encoders: string[]): string {
  if (/two-step/i.test(phrase) && /\bSVM\b/.test(phrase) && encoders.length > 0) {
    return `${encoders.join(" + ")} two-step SVM`;
  }
  return phrase;
}

export function evaluationSource(card: ModelCard): EvaluationSource {
  const notes = card.evaluation.notes;
  const referenceNote = notes.find((note) => REFERENCE_NOTE_PATTERN.test(note));
  const noHeldOutEstimate = notes.some((note) => NO_HELD_OUT_PATTERN.test(note));
  if (referenceNote) {
    const phrase = referenceNote.match(REFERENCE_NAME_PATTERN)?.[1]?.trim();
    return {
      kind: "reference",
      referenceName: phrase ? shortReferenceName(phrase, card.encoders) : "a related measured model",
      noHeldOutEstimate,
    };
  }
  const interim = INTERIM_PATTERN.test(card.name) || notes.some((note) => INTERIM_PATTERN.test(note));
  return { kind: interim ? "interim" : "own", referenceName: null, noHeldOutEstimate };
}

export interface ClassContext {
  kind: EvaluationKind;
  recall: string;
  fiveCategory: string;
  binary: string;
  splits: number;
  /** Main line, including the class recall and overall five-category accuracy. */
  sentence: string;
  /** Why the figure is not this exact model's, or null when it is. */
  caveat: string | null;
  cardHref: string;
}

export function classContext(card: ModelCard | undefined, label: FinalLabel): ClassContext | null {
  if (!card) return null;
  const { evaluation } = card;
  const recall = formatRate(evaluation.per_class_recall[label]);
  const fiveCategory = formatRate(evaluation.five_category_accuracy);
  const name = SHORT_NAMES[label].toLowerCase();
  const source = evaluationSource(card);
  const scope = `test, mean of ${evaluation.splits} patient splits`;
  const base = {
    kind: source.kind,
    recall,
    fiveCategory,
    binary: formatRate(evaluation.binary_accuracy),
    splits: evaluation.splits,
    cardHref: `/models/${encodeURIComponent(card.id)}`,
  };
  if (source.kind === "reference") {
    return {
      ...base,
      sentence:
        `Reference figure from the closest measured model (${source.referenceName}, ${scope}): ` +
        `it labelled ${recall} of truly ${name} test photos as ${name}, and its five-category accuracy is ${fiveCategory}.`,
      caveat: source.noHeldOutEstimate
        ? "They are not the deployed model's own figures: it has no held-out estimate of its own."
        : "They are not the deployed model's own figures.",
    };
  }
  if (source.kind === "interim") {
    return {
      ...base,
      sentence:
        `Model-card reference (${scope}): ${recall} of truly ${name} test photos were labelled ${name}; ` +
        `five-category accuracy ${fiveCategory}.`,
      caveat: "This is an interim deployment model, so these figures may not describe it exactly. The card says how they were measured.",
    };
  }
  return {
    ...base,
    sentence: `On held-out test patients, ${card.name} labelled ${recall} of truly ${name} photos as ${name}. Overall five-category accuracy is ${fiveCategory}.`,
    caveat: null,
  };
}

/** Short qualifier for places that show a card's headline accuracy next to its name. */
export function evaluationQualifier(card: ModelCard): string {
  const source = evaluationSource(card);
  if (source.kind === "reference") return `closest measured model: ${source.referenceName}`;
  if (source.kind === "interim") return "interim model; see card";
  return "";
}

const CENTRAL_REGION_PATTERN = /central (?:square|part|region|\d+(?:\.\d+)?%)|cent(?:er|re)[- ]crop/i;
const CROP_WARNING_PATTERN = /(?:encoders?|models?) sees? only|heatmaps? covers? (?:that|this|the) region/i;

/** True when the card says the encoders see only a central part of the photo. */
export function seesCentralRegion(card: ModelCard | undefined): boolean {
  if (!card) return false;
  const texts = [card.summary, ...card.limitations, ...card.architecture.map((step) => step.detail)];
  return texts.some((text) => CENTRAL_REGION_PATTERN.test(text));
}

export const CENTRAL_REGION_NOTE =
  "The model saw only the central part of the photo; the map covers that region and the edges outside it stay clear.";

const DISCLAIMER_PATTERN = /^research use only\b/i;

/**
 * Separates the server's crop warning (shown once, next to the heatmap) from the other warnings, and drops
 * research-use disclaimers that would repeat the notice every panel and report already carries.
 */
export function splitCropWarning(warnings: readonly string[]): { crop: string | null; others: string[] } {
  const crop = warnings.find((warning) => CROP_WARNING_PATTERN.test(warning)) ?? null;
  return { crop, others: warnings.filter((warning) => warning !== crop && !DISCLAIMER_PATTERN.test(warning)) };
}

/** The sentence that says which part of the photo the map covers: the server's own words when it sends them. */
export function cropNote(warnings: readonly string[], card: ModelCard | undefined): string | null {
  const { crop } = splitCropWarning(warnings);
  if (crop) return crop;
  return seesCentralRegion(card) ? CENTRAL_REGION_NOTE : null;
}

export type ConfidenceBand = "High" | "Moderate" | "Low" | "Very low";

/** Bands from the brief: High >= 90%, Moderate 70-90%, Low 50-70%, Very low < 50%. */
export function confidenceBand(confidence: number): ConfidenceBand {
  if (confidence >= 0.9) return "High";
  if (confidence >= 0.7) return "Moderate";
  if (confidence >= 0.5) return "Low";
  return "Very low";
}

export type CalibrationBin = NonNullable<ModelCard["evaluation"]["confidence_calibration"]>["bins"][number];

export function calibrationBin(card: ModelCard | undefined, confidence: number): CalibrationBin | null {
  const bins = card?.evaluation.confidence_calibration?.bins ?? [];
  const last = bins.length - 1;
  return (
    bins.find((bin, index) => confidence >= bin.lower && (confidence < bin.upper || (index === last && confidence <= bin.upper))) ??
    null
  );
}

function wholePercent(value: number): string {
  const percent = value <= 1 ? value * 100 : value;
  return `${Math.round(percent)}%`;
}

/** One honest sentence from the card's calibration table, or null when the card has none. */
export function calibrationSentence(card: ModelCard | undefined, confidence: number): string | null {
  const bin = calibrationBin(card, confidence);
  if (!bin) return null;
  return `On test patients, answers this confident were right ${wholePercent(bin.accuracy)} of the time (${wholePercent(bin.share)} of photos).`;
}
