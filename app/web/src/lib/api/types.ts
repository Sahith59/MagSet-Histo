import type { CamMethod } from "@/lib/labels";
import type { Health, ModelCard, PredictResult } from "./schemas";

export type ApiMode = "live" | "mock";

export interface PredictOptions {
  modelId: string;
  method: CamMethod;
  explain: boolean;
}

export interface WorkbenchApi {
  readonly mode: ApiMode;
  readonly baseUrl: string;
  health(signal?: AbortSignal): Promise<Health>;
  models(signal?: AbortSignal): Promise<ModelCard[]>;
  predict(file: File, options: PredictOptions, signal?: AbortSignal): Promise<PredictResult>;
  result(id: string, signal?: AbortSignal): Promise<PredictResult>;
}

export const ACCEPTED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".tif", ".tiff"] as const;
export const ACCEPTED_TYPES = ["image/png", "image/jpeg", "image/tiff"] as const;
export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;
export const MAX_MEGAPIXELS = 40;
