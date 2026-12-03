import { heatmapColor } from "./colormap";

export interface Grid {
  rows: number;
  cols: number;
  values: Float32Array;
}

export function toGrid(raw: number[][]): Grid | null {
  const rows = raw.length;
  const cols = rows > 0 ? raw[0].length : 0;
  if (rows === 0 || cols === 0 || raw.some((row) => row.length !== cols)) return null;
  const values = new Float32Array(rows * cols);
  raw.forEach((row, r) => row.forEach((v, c) => (values[r * cols + c] = v)));
  return { rows, cols, values };
}

/** Bilinear upsampling with cell-centred sampling, so the map lines up with the photo edges. */
export function upsample(grid: Grid, width: number, height: number): Float32Array {
  const out = new Float32Array(width * height);
  const { rows, cols, values } = grid;
  for (let y = 0; y < height; y++) {
    const gy = Math.min(rows - 1, Math.max(0, ((y + 0.5) / height) * rows - 0.5));
    const y0 = Math.floor(gy);
    const y1 = Math.min(rows - 1, y0 + 1);
    const fy = gy - y0;
    for (let x = 0; x < width; x++) {
      const gx = Math.min(cols - 1, Math.max(0, ((x + 0.5) / width) * cols - 0.5));
      const x0 = Math.floor(gx);
      const x1 = Math.min(cols - 1, x0 + 1);
      const fx = gx - x0;
      const top = values[y0 * cols + x0] * (1 - fx) + values[y0 * cols + x1] * fx;
      const bottom = values[y1 * cols + x0] * (1 - fx) + values[y1 * cols + x1] * fx;
      out[y * width + x] = top * (1 - fy) + bottom * fy;
    }
  }
  return out;
}

/** Colours a 0-1 grid over the whole canvas, opaque, with the same jet mapping the API uses for its overlays. */
export function heatmapImageData(grid: Grid, width: number, height: number): ImageData {
  const scores = upsample(grid, width, height);
  const image = new ImageData(width, height);
  for (let i = 0; i < scores.length; i++) {
    const rgb = heatmapColor(scores[i]);
    image.data[i * 4] = rgb[0];
    image.data[i * 4 + 1] = rgb[1];
    image.data[i * 4 + 2] = rgb[2];
    image.data[i * 4 + 3] = 255;
  }
  return image;
}

/** Resolution for on-screen rendering: fine enough to look smooth when scaled by CSS. */
export function renderSize(grid: Grid, aspect: number): { width: number; height: number } {
  const height = Math.min(360, Math.max(grid.rows * 12, 96));
  return { width: Math.round(height * aspect), height };
}

export function hasOverlayImage(overlay: string): boolean {
  return overlay.startsWith("data:image/");
}

export type Region = readonly [number, number, number, number];
export const FULL_REGION: Region = [0, 0, 1, 1];

/** The part of the photo a map covers, as fractions; anything malformed falls back to the whole photo. */
export function viewRegion(map: { region?: readonly number[] } | null | undefined): Region {
  const region = map?.region;
  if (!region || region.length !== 4) return FULL_REGION;
  const [x0, y0, x1, y1] = region;
  const valid = 0 <= x0 && x0 < x1 && x1 <= 1 && 0 <= y0 && y0 < y1 && y1 <= 1;
  return valid ? [x0, y0, x1, y1] : FULL_REGION;
}

export function isFullRegion([x0, y0, x1, y1]: Region): boolean {
  return x0 === 0 && y0 === 0 && x1 === 1 && y1 === 1;
}

/** Size and offset (in % of a parent cropped to `region`) that place a whole-photo layer so only `region` shows. */
export function cropPlacement([x0, y0, x1, y1]: Region): { width: string; height: string; left: string; top: string } {
  const width = x1 - x0;
  const height = y1 - y0;
  return {
    width: `${100 / width}%`,
    height: `${100 / height}%`,
    left: `${(-x0 / width) * 100}%`,
    top: `${(-y0 / height) * 100}%`,
  };
}
