import type { ModelCard, PredictResult } from "@/lib/api";
import type { HistoryEntry } from "@/lib/history";

export function makeResult(overrides: Partial<PredictResult> = {}): PredictResult {
  return {
    id: "3f1c2a90-0000-4000-8000-000000000001",
    model_id: "uni2h-conch",
    filename: "field-ductal-400x.png",
    created_at: "2026-12-01T20:14:03.000Z",
    image: { width: 700, height: 460, preview: "data:image/jpeg;base64,AAAA" },
    step1: { label: "malignant", p_malignant: 0.83, threshold: 0.5 },
    step2: { applied: true, label: "ductal", probabilities: { ductal: 0.71, lobular: 0.14, mucinous: 0.09, papillary: 0.06 } },
    final: { label: "ductal", display: "Ductal carcinoma", confidence: 0.5893 },
    heatmaps: [
      { target: "malignant", method: "gradcam", overlay: "data:image/png;base64,AAAA", raw: [[0, 0.5], [1, 0.2]] },
      { target: "ductal", method: "gradcam", overlay: "data:image/png;base64,AAAA", raw: [[0.1, 0.9], [0.3, 0.2]] },
    ],
    timing_ms: { total: 1840, encode: 620, explain: 1100 },
    warnings: ["Photo is 1024 × 768 px; BreakHis photos are 700 × 460."],
    ...overrides,
  };
}

export function makeBenignResult(): PredictResult {
  return makeResult({
    id: "3f1c2a90-0000-4000-8000-000000000002",
    filename: "field-benign-100x.png",
    step1: { label: "benign", p_malignant: 0.21, threshold: 0.5 },
    step2: { applied: false, label: null, probabilities: { ductal: 0.52, lobular: 0.2, mucinous: 0.18, papillary: 0.1 } },
    final: { label: "benign", display: "Benign", confidence: 0.79 },
    warnings: [],
  });
}

export function makeCard(overrides: Partial<ModelCard> = {}): ModelCard {
  return {
    id: "uni2h-conch",
    name: "UNI2-h",
    encoders: ["UNI2-h"],
    summary: "Frozen UNI2-h with two heads.",
    architecture: [{ step: "Encode", detail: "Frozen encoder." }],
    evaluation: {
      protocol: "Lang patient split.",
      unit: "photo",
      splits: 10,
      five_category_accuracy: 0.7083,
      binary_accuracy: 0.9262,
      macro_f1: 0.5155,
      per_class_recall: { benign: 0.867, ductal: 0.8321, lobular: 0.4307, mucinous: 0.4229, papillary: 0.1011 },
      sd_five_category: 0.0466,
      notes: [],
      confidence_calibration: {
        source: "test photos pooled over 10 patient splits (11,218 photos); bands fixed before counting",
        definition: "confidence = P(benign) for a benign answer, or P(malignant) x P(subtype | malignant) for a carcinoma answer",
        bins: [
          { lower: 0, upper: 0.5, accuracy: 0.3147, photos: 1004, share: 0.0895 },
          { lower: 0.5, upper: 0.7, accuracy: 0.5171, photos: 2249, share: 0.2005 },
          { lower: 0.7, upper: 0.9, accuracy: 0.7168, photos: 3567, share: 0.318 },
          { lower: 0.9, upper: 1, accuracy: 0.8956, photos: 4398, share: 0.392 },
        ],
      },
    },
    limitations: [],
    status: "ready",
    ...overrides,
  };
}

export function makeEntry(overrides: Partial<HistoryEntry> = {}): HistoryEntry {
  return {
    id: "a",
    filename: "alpha.png",
    createdAt: "2026-12-01T10:00:00.000Z",
    source: "live",
    modelId: "uni2h-conch",
    modelName: "UNI2-h + CONCH (Lang preprocessing)",
    method: "gradcam",
    step1Label: "malignant",
    pMalignant: 0.8,
    threshold: 0.5,
    step2Applied: true,
    probabilities: { ductal: 0.7, lobular: 0.1, mucinous: 0.1, papillary: 0.1 },
    topSubtype: "ductal",
    topSubtypeP: 0.7,
    finalLabel: "ductal",
    finalDisplay: "Ductal carcinoma",
    confidence: 0.56,
    totalMs: 1200,
    warnings: [],
    width: 700,
    height: 460,
    thumb: null,
    ...overrides,
  };
}

/** Mirrors the live interim card: figures from a sibling SVM arm, not the deployed head. */
export function makeInterimCard(): ModelCard {
  const base = makeCard();
  return makeCard({
    name: "UNI2-h (interim deployment model)",
    summary:
      "Interim deployment model: frozen UNI2-h features of the central square of one photo, a logistic benign/malignant gate, then a logistic four-way carcinoma head.",
    evaluation: {
      ...base.evaluation,
      five_category_accuracy: 0.6854,
      binary_accuracy: 0.9106,
      macro_f1: 0.4558,
      per_class_recall: { benign: 0.7974, ductal: 0.9162, lobular: 0.2937, mucinous: 0.2369, papillary: 0.0726 },
      sd_five_category: 0.0614,
      notes: [
        "Closest measured equivalent: the two-step RBF SVM on the same frozen UNI2-h CLS features (arm uni_svm), not this exact logistic head.",
        "This deployment model was refit on all 7,909 BreakHis photos, so no held-out estimate exists for it. A BreakHis photo you upload was part of its training data.",
      ],
    },
    limitations: ["The encoders see only the central square of the photo."],
  });
}
