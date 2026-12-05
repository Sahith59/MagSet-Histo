export function downloadText(filename: string, text: string, type: string): void {
  const blob = new Blob([text], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function timestampForFile(date = new Date()): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}`;
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Image failed to load"));
    image.src = src;
  });
}

export async function makeThumbnail(src: string, height = 72): Promise<string | null> {
  try {
    const image = await loadImage(src);
    const width = Math.max(1, Math.round((image.naturalWidth / image.naturalHeight) * height));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) return null;
    context.drawImage(image, 0, 0, width, height);
    return canvas.toDataURL("image/jpeg", 0.72);
  } catch {
    return null;
  }
}

/** Draws the photo with a heatmap canvas on top, for printing. */
/** Blends a whole-photo overlay onto the photo and keeps only `region` (fractions x0, y0, x1, y1). */
export async function compositeOverlay(
  photoSrc: string,
  overlay: HTMLCanvasElement | string,
  opacity: number,
  region: readonly [number, number, number, number] = [0, 0, 1, 1],
): Promise<string | null> {
  try {
    const photo = await loadImage(photoSrc);
    const full = document.createElement("canvas");
    full.width = photo.naturalWidth;
    full.height = photo.naturalHeight;
    const context = full.getContext("2d");
    if (!context) return null;
    context.drawImage(photo, 0, 0);
    context.globalAlpha = opacity;
    const layer = typeof overlay === "string" ? await loadImage(overlay) : overlay;
    context.imageSmoothingQuality = "high";
    context.drawImage(layer, 0, 0, full.width, full.height);
    const [x0, y0, x1, y1] = region;
    const sx = Math.round(x0 * full.width);
    const sy = Math.round(y0 * full.height);
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(x1 * full.width) - sx);
    canvas.height = Math.max(1, Math.round(y1 * full.height) - sy);
    canvas.getContext("2d")?.drawImage(full, sx, sy, canvas.width, canvas.height, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.9);
  } catch {
    return null;
  }
}
