import { SUBTYPES, CLASS_NAMES, type Subtype } from "@/lib/labels";
import { heatmapImageData, toGrid } from "@/lib/heatmap";
import { ApiError } from "./errors";
import { MOCK_MODEL_CARDS } from "./mock-cards";
import type { Health, Heatmap, ModelCard, PredictResult } from "./schemas";
import {
  ACCEPTED_EXTENSIONS,
  ACCEPTED_TYPES,
  MAX_UPLOAD_BYTES,
  type PredictOptions,
  type WorkbenchApi,
} from "./types";

export const MOCK_WARNING = "Mock response generated in the browser. No model was run.";
const PREVIEW_LONG_SIDE = 1024;
const THRESHOLD = 0.5;

function hashString(text: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

function seededRandom(seed: number): () => number {
  let state = seed || 1;
  const next = () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = 0; i < 5; i++) next();
  return next;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new ApiError("aborted"));
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(new ApiError("aborted"));
      },
      { once: true },
    );
  });
}

function hasAcceptedType(file: File): boolean {
  const name = file.name.toLowerCase();
  return (
    (ACCEPTED_TYPES as readonly string[]).includes(file.type) ||
    ACCEPTED_EXTENSIONS.some((extension) => name.endsWith(extension))
  );
}

function isTiff(file: File): boolean {
  return file.type === "image/tiff" || /\.tiff?$/i.test(file.name);
}

function makeCanvas(width: number, height: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) throw new ApiError("internal", { serverMessage: "Canvas is not available in this browser." });
  return [canvas, context];
}

function fitLongSide(width: number, height: number, longSide: number): { width: number; height: number } {
  const scale = Math.min(1, longSide / Math.max(width, height));
  return { width: Math.round(width * scale), height: Math.round(height * scale) };
}

function placeholderPreview(): { width: number; height: number; preview: string } {
  const [canvas, context] = makeCanvas(700, 460);
  context.fillStyle = "#c9ceca";
  context.fillRect(0, 0, 700, 460);
  context.strokeStyle = "#b8bebb";
  context.lineWidth = 1;
  for (let x = -460; x < 700; x += 18) {
    context.beginPath();
    context.moveTo(x, 460);
    context.lineTo(x + 460, 0);
    context.stroke();
  }
  context.fillStyle = "#3f4744";
  context.font = "500 18px system-ui, sans-serif";
  context.fillText("TIFF preview is not rendered in mock mode", 32, 236);
  return { width: 700, height: 460, preview: canvas.toDataURL("image/jpeg", 0.86) };
}

async function decodePreview(file: File): Promise<{ width: number; height: number; preview: string }> {
  try {
    const bitmap = await createImageBitmap(file);
    const size = fitLongSide(bitmap.width, bitmap.height, PREVIEW_LONG_SIDE);
    const [canvas, context] = makeCanvas(size.width, size.height);
    context.drawImage(bitmap, 0, 0, size.width, size.height);
    const original = { width: bitmap.width, height: bitmap.height };
    bitmap.close();
    return { ...original, preview: canvas.toDataURL("image/jpeg", 0.88) };
  } catch {
    if (isTiff(file)) return placeholderPreview();
    throw new ApiError("invalid_image", { status: 422, serverMessage: "Mock decoder could not read this file." });
  }
}

function blobGrid(rows: number, cols: number, random: () => number, anchor?: [number, number]): number[][] {
  const blobs = Array.from({ length: 2 + Math.floor(random() * 3) }, (_, i) => ({
    y: i === 0 && anchor ? anchor[0] : random() * rows,
    x: i === 0 && anchor ? anchor[1] : random() * cols,
    sigma: 1.6 + random() * 3.2,
    weight: i === 0 ? 1 : 0.35 + random() * 0.55,
  }));
  const raw = Array.from({ length: rows }, (_, r) =>
    Array.from({ length: cols }, (_, c) =>
      blobs.reduce((sum, blob) => {
        const d2 = (r - blob.y) ** 2 + (c - blob.x) ** 2;
        return sum + blob.weight * Math.exp(-d2 / (2 * blob.sigma ** 2));
      }, random() * 0.04),
    ),
  );
  const max = Math.max(...raw.flat());
  return raw.map((row) => row.map((v) => Number((v / max).toFixed(4))));
}

function overlayFor(raw: number[][], width: number, height: number): string {
  const grid = toGrid(raw);
  const [canvas, context] = makeCanvas(width, height);
  if (grid) context.putImageData(heatmapImageData(grid, width, height), 0, 0);
  return canvas.toDataURL("image/png");
}

function softmax(logits: number[]): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

interface Decision {
  pMalignant: number;
  probabilities: Record<Subtype, number>;
  top: Subtype;
}

function decide(random: () => number): Decision {
  const malignantLeaning = random() < 0.66;
  const spread = 0.49 * Math.pow(random(), 0.35);
  const pMalignant = malignantLeaning ? 0.5 + spread : 0.5 - spread;
  const logits = [1.5, -0.3, -0.5, -0.9].map((bias) => bias + (random() - 0.5) * 2.6);
  const values = softmax(logits).map((p) => Number(p.toFixed(4)));
  const probabilities = Object.fromEntries(SUBTYPES.map((s, i) => [s, values[i]])) as Record<Subtype, number>;
  const top = SUBTYPES.reduce((best, s) => (probabilities[s] > probabilities[best] ? s : best), SUBTYPES[0]);
  return { pMalignant: Number(pMalignant.toFixed(4)), probabilities, top };
}

function warningsFor(width: number, height: number, pMalignant: number): string[] {
  const warnings = [MOCK_WARNING];
  if (Math.abs(pMalignant - THRESHOLD) < 0.06) {
    warnings.push("P(malignant) is within 0.06 of the threshold; a small change to the photo could flip step 1.");
  }
  if (!(width === 700 && (height === 460 || height === 456))) {
    warnings.push(`Photo is ${width} × ${height} px; BreakHis photos are 700 × 460. Scores may be less reliable.`);
  }
  return warnings;
}

function validate(file: File): void {
  if (!hasAcceptedType(file)) {
    throw new ApiError("unsupported_media", { status: 415, serverMessage: `Mock API rejected type "${file.type || "unknown"}".` });
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new ApiError("too_large", { status: 413, serverMessage: "Mock API limit is 20 MB." });
  }
  if (/unreadable/i.test(file.name)) {
    throw new ApiError("invalid_image", { status: 422, serverMessage: "Mock API was asked to treat this file as unreadable." });
  }
}

async function mockPredict(file: File, options: PredictOptions, signal?: AbortSignal): Promise<PredictResult> {
  validate(file);
  const card = MOCK_MODEL_CARDS.find((c) => c.id === options.modelId);
  if (!card) throw new ApiError("model_unavailable", { status: 503, serverMessage: `Unknown model "${options.modelId}".` });

  const random = seededRandom(hashString(`${file.name}:${file.size}:${options.modelId}`));
  const image = await decodePreview(file);
  const decision = decide(random);
  const malignant = decision.pMalignant >= THRESHOLD;
  const timing = {
    encode: Math.round(380 + random() * 520),
    explain: options.explain ? Math.round(520 + random() * 880) : 0,
  };
  await sleep((timing.encode + timing.explain) * 0.7, signal);

  const preview = new Image();
  preview.src = image.preview;
  await preview.decode().catch(() => undefined);
  const size = { width: preview.naturalWidth || image.width, height: preview.naturalHeight || image.height };
  const rows = 16;
  const cols = Math.max(8, Math.round((rows * image.width) / image.height));
  const malignantRaw = blobGrid(rows, cols, random);
  const anchor: [number, number] = [random() * rows, random() * cols];
  const heatmaps: Heatmap[] = options.explain
    ? [
        { target: malignant ? "malignant" : "benign", method: options.method, raw: malignantRaw, overlay: overlayFor(malignantRaw, size.width, size.height) },
        (() => {
          const raw = blobGrid(rows, cols, random, anchor);
          return { target: decision.top, method: options.method, raw, overlay: overlayFor(raw, size.width, size.height) };
        })(),
      ]
    : [];

  const finalLabel = malignant ? decision.top : "benign";
  return {
    id: crypto.randomUUID(),
    model_id: card.id,
    filename: file.name,
    created_at: new Date().toISOString(),
    image,
    step1: { label: malignant ? "malignant" : "benign", p_malignant: decision.pMalignant, threshold: THRESHOLD },
    step2: { applied: malignant, label: malignant ? decision.top : null, probabilities: decision.probabilities },
    final: {
      label: finalLabel,
      display: CLASS_NAMES[finalLabel],
      confidence: malignant ? decision.pMalignant * decision.probabilities[decision.top] : 1 - decision.pMalignant,
    },
    heatmaps,
    timing_ms: { ...timing, total: timing.encode + timing.explain + Math.round(40 + random() * 80) },
    warnings: warningsFor(image.width, image.height, decision.pMalignant),
  };
}

export function createMockApi(): WorkbenchApi {
  const results = new Map<string, PredictResult>();
  return {
    mode: "mock",
    baseUrl: "mock://in-browser",
    async health(signal): Promise<Health> {
      await sleep(120, signal);
      return {
        status: "ok",
        device: "cpu",
        models: MOCK_MODEL_CARDS.map((card) => ({ id: card.id, status: card.status, detail: "Mock model" })),
      };
    },
    async models(signal): Promise<ModelCard[]> {
      await sleep(160, signal);
      return MOCK_MODEL_CARDS;
    },
    async predict(file, options, signal) {
      const result = await mockPredict(file, options, signal);
      results.set(result.id, result);
      return result;
    },
    async result(id, signal) {
      await sleep(80, signal);
      const found = results.get(id);
      if (!found) throw new ApiError("not_found", { status: 404, serverMessage: "No result with this id; results expire after 30 minutes." });
      return found;
    },
  };
}
