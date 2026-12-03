export type Rgb = readonly [number, number, number];

type Segment = readonly (readonly [number, number])[];

/** matplotlib's "jet" segment data per channel: the same table the API uses for its overlay PNGs. */
const JET_SEGMENTS: readonly Segment[] = [
  [[0, 0], [0.35, 0], [0.66, 1], [0.89, 1], [1, 0.5]],
  [[0, 0], [0.125, 0], [0.375, 1], [0.64, 1], [0.91, 0], [1, 0]],
  [[0, 0.5], [0.11, 1], [0.34, 1], [0.65, 0], [1, 0]],
];

function clamp01(value: number): number {
  if (Number.isNaN(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

function channel(segment: Segment, x: number): number {
  for (let i = 1; i < segment.length; i++) {
    const [x1, y1] = segment[i];
    if (x <= x1) {
      const [x0, y0] = segment[i - 1];
      return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0);
    }
  }
  return segment[segment.length - 1][1];
}

export function heatmapColor(score: number): Rgb {
  const x = clamp01(score);
  const [r, g, b] = JET_SEGMENTS.map((segment) => Math.round(channel(segment, x) * 255));
  return [r, g, b];
}

export function rgbCss([r, g, b]: Rgb): string {
  return `rgb(${r} ${g} ${b})`;
}

export function heatmapGradientCss(steps = 16): string {
  const parts = Array.from({ length: steps + 1 }, (_, i) => `${rgbCss(heatmapColor(i / steps))} ${(i / steps) * 100}%`);
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}
