import type { ModelCard } from "./schemas";

/**
 * Mock model card. The figures copy the served Lang-preprocessing model's card
 * (test rows, mean of 10 patient splits) so the layout can be judged with real
 * magnitudes. The live API's cards are the reference; mock mode labels these as mock.
 */
const PROTOCOL =
  "Lang et al. (SPIE 2021) patient split, 10 outer shuffles. The held-out 30% of patient IDs is cut into 15% validation (11 IDs) and 15% test (12 IDs). Selection used validation rows only; test was scored once.";

const SHARED_LIMITATIONS = [
  "Training has only 3 lobular, 4 papillary and 7 mucinous patients, so rare subtypes are recognised far less often than ductal.",
  "Each photo is judged alone. No patient-level averaging is applied.",
  "Related filename stems can cross training and test in these splits because the protocol counts patient IDs.",
  "Research use only. Not a medical device and not validated for clinical diagnosis.",
];

const CALIBRATION_SOURCE = "test photos pooled over 10 patient splits (11,218 photos); bands fixed before counting";
const CALIBRATION_DEFINITION =
  "confidence = P(benign) for a benign answer, or P(malignant) x P(subtype | malignant) for a carcinoma answer";

function calibration(accuracy: number[], share: number[], photos: number[]) {
  const edges = [0, 0.5, 0.7, 0.9, 1];
  return {
    source: CALIBRATION_SOURCE,
    definition: CALIBRATION_DEFINITION,
    bins: accuracy.map((value, i) => ({ lower: edges[i], upper: edges[i + 1], accuracy: value, photos: photos[i], share: share[i] })),
  };
}

export const MOCK_MODEL_CARDS: ModelCard[] = [
  {
    id: "uni2h-conch",
    name: "UNI2-h + CONCH (Lang preprocessing)",
    encoders: ["UNI2-h", "CONCH"],
    summary:
      "UNI2-h and CONCH features are concatenated before two small heads that make the two-step decision.",
    architecture: [
      { step: "Encode", detail: "Frozen UNI2-h and frozen CONCH each read the photo (Lang preprocessing); their features are concatenated." },
      { step: "Step 1: benign or malignant", detail: "A gate head outputs P(malignant) from the joint features." },
      { step: "Step 2: malignant subtype", detail: "A subtype head trained on malignant photos splits the estimate across the four carcinoma types." },
      { step: "Answer", detail: "Benign if step 1 is below threshold, otherwise the top step-2 subtype." },
    ],
    evaluation: {
      protocol: PROTOCOL,
      unit: "photo",
      splits: 10,
      five_category_accuracy: 0.7001,
      binary_accuracy: 0.9237,
      macro_f1: 0.49,
      per_class_recall: { benign: 0.8631, ductal: 0.8527, lobular: 0.3751, mucinous: 0.3254, papillary: 0.0985 },
      sd_five_category: 0.0579,
      notes: [
        "Accuracies and recalls are fractions of test photos; the SD is the sample SD over the 10 test splits.",
        "On the same test splits a UNI2-h-only version, now retired from this app, scored 71.14% five-category.",
      ],
      confidence_calibration: calibration([0.327, 0.528, 0.713, 0.883], [0.096, 0.204, 0.326, 0.374], [1077, 2288, 3657, 4196]),
    },
    limitations: SHARED_LIMITATIONS,
    status: "ready",
  },
];
