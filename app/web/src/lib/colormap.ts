export type Rgb = readonly [number, number, number];

/** Eleven evenly spaced viridis samples: the same table the API uses for its overlay PNGs. */
const VIRIDIS_STOPS: readonly Rgb[] = [
  [0x44, 0x01, 0x54],
  [0x48, 0x24, 0x75],
  [0x41, 0x44, 0x87],
  [0x35, 0x5f, 0x8d],
  [0x2a, 0x78, 0x8e],
  [0x21, 0x91, 0x8c],
  [0x22, 0xa8, 0x84],
  [0x44, 0xbf, 0x70],
  [0x7a, 0xd1, 0x51],
  [0xbd, 0xdf, 0x26],
  [0xfd, 0xe7, 0x25],
];

export const HEATMAP_RAMP = { transparentBelow: 0.2, maxAlpha: 0.85 } as const;

function clamp01(value: number): number {
  if (Number.isNaN(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

export function heatmapColor(score: number): Rgb {
  const position = clamp01(score) * (VIRIDIS_STOPS.length - 1);
  const index = Math.min(VIRIDIS_STOPS.length - 2, Math.floor(position));
  const local = position - index;
  const from = VIRIDIS_STOPS[index];
  const to = VIRIDIS_STOPS[index + 1];
  return [
    Math.round(from[0] + (to[0] - from[0]) * local),
    Math.round(from[1] + (to[1] - from[1]) * local),
    Math.round(from[2] + (to[2] - from[2]) * local),
  ];
}

export function heatmapAlpha(score: number): number {
  const { transparentBelow, maxAlpha } = HEATMAP_RAMP;
  return clamp01((clamp01(score) - transparentBelow) / (1 - transparentBelow)) * maxAlpha;
}

export function rgbCss([r, g, b]: Rgb): string {
  return `rgb(${r} ${g} ${b})`;
}

export function heatmapGradientCss(steps = 10): string {
  const parts = Array.from({ length: steps + 1 }, (_, i) => `${rgbCss(heatmapColor(i / steps))} ${(i / steps) * 100}%`);
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}
