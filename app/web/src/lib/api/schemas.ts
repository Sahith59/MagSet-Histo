import { z } from "zod";
import { FINAL_LABELS, HEATMAP_TARGETS, SUBTYPES } from "@/lib/labels";

const finite = z.number().finite();

export const ModelStatusSchema = z.enum(["ready", "loading", "unavailable"]);
export type ModelStatus = z.infer<typeof ModelStatusSchema>;

export const HealthSchema = z.object({
  status: z.enum(["ok", "degraded"]),
  device: z.string(),
  models: z.array(
    z.object({
      id: z.string(),
      status: ModelStatusSchema,
      detail: z.string().nullable().optional(),
    }),
  ),
});
export type Health = z.infer<typeof HealthSchema>;

const subtypeRecord = z.object({
  ductal: finite,
  lobular: finite,
  mucinous: finite,
  papillary: finite,
});

export const ModelCardSchema = z.object({
  id: z.string(),
  name: z.string(),
  encoders: z.array(z.string()),
  summary: z.string(),
  architecture: z.array(z.object({ step: z.string(), detail: z.string() })),
  evaluation: z.object({
    protocol: z.string(),
    unit: z.string(),
    splits: z.number().int().nonnegative(),
    five_category_accuracy: finite,
    binary_accuracy: finite,
    macro_f1: finite,
    per_class_recall: subtypeRecord.extend({ benign: finite }),
    sd_five_category: finite,
    notes: z.array(z.string()),
    confidence_calibration: z
      .object({
        source: z.string(),
        definition: z.string(),
        bins: z.array(
          z.object({
            lower: finite,
            upper: finite,
            accuracy: finite,
            photos: z.number().int().nonnegative(),
            share: finite,
          }),
        ),
      })
      .optional(),
  }),
  limitations: z.array(z.string()),
  status: ModelStatusSchema,
});
export type ModelCard = z.infer<typeof ModelCardSchema>;

// The contract says "list of model cards"; a `{ models: [...] }` envelope is accepted too.
export const ModelCardsSchema = z.union([
  z.array(ModelCardSchema),
  z.object({ models: z.array(ModelCardSchema) }).transform((body) => body.models),
]);

export const HeatmapSchema = z.object({
  target: z.enum(HEATMAP_TARGETS),
  method: z.string(),
  overlay: z.string(),
  raw: z.array(z.array(finite)),
  // Part of the photo the model read, as fractions [x0, y0, x1, y1]; absent means the whole photo.
  region: z.tuple([finite, finite, finite, finite]).optional(),
});
export type Heatmap = z.infer<typeof HeatmapSchema>;

export const PredictResultSchema = z.object({
  id: z.string(),
  model_id: z.string(),
  filename: z.string(),
  created_at: z.string(),
  image: z.object({
    width: z.number().int().positive(),
    height: z.number().int().positive(),
    preview: z.string(),
  }),
  step1: z.object({
    label: z.enum(["benign", "malignant"]),
    p_malignant: finite,
    threshold: finite,
  }),
  step2: z.object({
    applied: z.boolean(),
    label: z.enum(SUBTYPES).nullable(),
    probabilities: subtypeRecord,
  }),
  final: z.object({ label: z.enum(FINAL_LABELS), display: z.string(), confidence: finite.optional() }),
  heatmaps: z.array(HeatmapSchema),
  timing_ms: z.object({ total: finite, encode: finite, explain: finite }),
  warnings: z.array(z.string()),
});
export type PredictResult = z.infer<typeof PredictResultSchema>;

export const ApiErrorBodySchema = z.object({
  error: z.object({ code: z.string(), message: z.string() }),
});
