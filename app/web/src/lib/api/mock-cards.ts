import type { ModelCard } from "./schemas";

/**
 * Mock model cards. The figures copy the served Lang-preprocessing models' cards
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
    id: "uni2h",
    name: "UNI2-h (Lang preprocessing)",
    encoders: ["UNI2-h"],
    summary:
      "A frozen UNI2-h pathology encoder reads the photo after Lang preprocessing; two small heads make the two-step decision.",
    architecture: [
      { step: "Encode", detail: "The photo is squashed to 256 × 256 and center-cropped to 224 (Lang preprocessing); frozen UNI2-h reads it as patch tokens." },
      { step: "Step 1: benign or malignant", detail: "A gate head outputs P(malignant); at or above the threshold the photo is treated as malignant." },
      { step: "Step 2: malignant subtype", detail: "A subtype head trained on malignant photos splits the estimate across ductal, lobular, mucinous and papillary." },
      { step: "Answer", detail: "Benign if step 1 is below threshold, otherwise the top step-2 subtype." },
    ],
    evaluation: {
      protocol: PROTOCOL,
      unit: "photo",
      splits: 10,
      five_category_accuracy: 0.7083,
      binary_accuracy: 0.9262,
      macro_f1: 0.5155,
      per_class_recall: { benign: 0.867, ductal: 0.8321, lobular: 0.4307, mucinous: 0.4229, papillary: 0.1011 },
      sd_five_category: 0.0466,
      notes: ["Accuracies and recalls are fractions of test photos; the SD is the sample SD over the 10 test splits."],
      confidence_calibration: calibration([0.3147, 0.5171, 0.7168, 0.8956], [0.0895, 0.2005, 0.318, 0.392], [1004, 2249, 3567, 4398]),
    },
    limitations: SHARED_LIMITATIONS,
    status: "ready",
  },
  {
    id: "uni2h-conch",
    name: "UNI2-h + CONCH (Lang preprocessing)",
    encoders: ["UNI2-h", "CONCH"],
    summary:
      "UNI2-h and CONCH features are concatenated before the same two-step heads.",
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
      five_category_accuracy: 0.701,
      binary_accuracy: 0.9251,
      macro_f1: 0.4924,
      per_class_recall: { benign: 0.8663, ductal: 0.8504, lobular: 0.3785, mucinous: 0.3407, papillary: 0.1038 },
      sd_five_category: 0.0562,
      notes: [
        "Accuracies and recalls are fractions of test photos; the SD is the sample SD over the 10 test splits.",
        "On the same test splits the UNI2-h-only Lang model scored higher (70.83% five-category).",
      ],
      confidence_calibration: calibration([0.3343, 0.5245, 0.7015, 0.8877], [0.0928, 0.2, 0.3261, 0.3811], [1041, 2244, 3658, 4275]),
    },
    limitations: SHARED_LIMITATIONS,
    status: "ready",
  },
];
