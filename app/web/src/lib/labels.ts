export const SUBTYPES = ["ductal", "lobular", "mucinous", "papillary"] as const;
export type Subtype = (typeof SUBTYPES)[number];

export const FINAL_LABELS = ["benign", ...SUBTYPES] as const;
export type FinalLabel = (typeof FINAL_LABELS)[number];

/** Step 1 explains the class chosen at step 1 (benign or malignant); step 2 explains the top subtype. */
export const HEATMAP_TARGETS = ["benign", "malignant", ...SUBTYPES] as const;
export type HeatmapTarget = (typeof HEATMAP_TARGETS)[number];

export const CAM_METHODS = ["gradcam", "gradcam++"] as const;
export type CamMethod = (typeof CAM_METHODS)[number];

export const CLASS_NAMES: Record<FinalLabel, string> = {
  benign: "Benign",
  ductal: "Ductal carcinoma",
  lobular: "Lobular carcinoma",
  mucinous: "Mucinous carcinoma",
  papillary: "Papillary carcinoma",
};

export const SHORT_NAMES: Record<FinalLabel, string> = {
  benign: "Benign",
  ductal: "Ductal",
  lobular: "Lobular",
  mucinous: "Mucinous",
  papillary: "Papillary",
};

export const TARGET_NAMES: Record<HeatmapTarget, string> = {
  benign: "Benign",
  malignant: "Malignant",
  ductal: "Ductal",
  lobular: "Lobular",
  mucinous: "Mucinous",
  papillary: "Papillary",
};

export const METHOD_NAMES: Record<CamMethod, string> = {
  gradcam: "Grad-CAM",
  "gradcam++": "Grad-CAM++",
};

export function methodName(method: string | null | undefined): string {
  if (!method) return "None";
  return METHOD_NAMES[method as CamMethod] ?? method;
}

export function topSubtype(probabilities: Record<Subtype, number>): {
  label: Subtype;
  p: number;
} {
  return SUBTYPES.reduce<{ label: Subtype; p: number }>(
    (best, label) =>
      probabilities[label] > best.p ? { label, p: probabilities[label] } : best,
    { label: SUBTYPES[0], p: probabilities[SUBTYPES[0]] },
  );
}

export const STEP1_TARGETS: readonly HeatmapTarget[] = ["benign", "malignant"];
