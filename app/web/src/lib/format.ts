function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

export function formatProb(p: number, digits = 2): string {
  return clamp01(p).toFixed(digits);
}

/** Rates from the API may arrive as fractions (0.7083) or percentages (70.83). */
export function isFraction(value: number): boolean {
  return Math.abs(value) <= 1;
}

export function toPercent(value: number): number {
  return isFraction(value) ? value * 100 : value;
}

export function formatRate(value: number, digits = 2): string {
  return `${toPercent(value).toFixed(digits)}%`;
}

/** SD shares the unit of the accuracy it describes; shown in percentage points. */
export function formatSd(sd: number, reference: number, digits = 2): string {
  const points = isFraction(reference) ? sd * 100 : sd;
  return `${points.toFixed(digits)} pp`;
}

export function formatF1(value: number): string {
  return isFraction(value) ? value.toFixed(3) : value.toFixed(2);
}

export function formatMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

export function formatSeconds(ms: number): string {
  return `${(ms / 1000).toFixed(1)} s`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatClock(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function shortId(id: string): string {
  return id.length > 8 ? id.slice(0, 8) : id;
}
