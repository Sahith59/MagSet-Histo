"""Viridis-like perceptually uniform colormap and RGBA heatmap overlays, without matplotlib."""
import numpy as np
import torch
from torch.nn import functional as F

# Eleven evenly spaced samples of matplotlib's viridis, interpolated linearly into a 256-entry table.
VIRIDIS_STOPS = ("440154", "482475", "414487", "355f8d", "2a788e", "21918c",
                 "22a884", "44bf70", "7ad151", "bddf26", "fde725")
TRANSPARENT_BELOW = 0.2
MAX_ALPHA = 0.85


def _lut():
    stops = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in VIRIDIS_STOPS], dtype=np.float64)
    positions = np.linspace(0.0, 1.0, len(stops))
    grid = np.linspace(0.0, 1.0, 256)
    return np.stack([np.interp(grid, positions, stops[:, c]) for c in range(3)], axis=1).round().astype(np.uint8)


LUT = _lut()


def resize_grid(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    tensor = torch.as_tensor(np.ascontiguousarray(grid), dtype=torch.float32)[None, None]
    resized = F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
    return resized[0, 0].clamp_(0.0, 1.0).numpy()


def overlay_rgba(grid: np.ndarray, size: tuple, box: tuple) -> np.ndarray:
    """Color a 0..1 grid over `box` (x0, y0, x1, y1 in preview pixels) of a transparent canvas of `size` (w, h)."""
    width, height = size
    x0, y0, x1, y1 = box
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    if x1 <= x0 or y1 <= y0:
        return canvas
    values = resize_grid(grid, y1 - y0, x1 - x0)
    index = np.clip((values * 255.0).round().astype(np.int64), 0, 255)
    alpha = np.clip((values - TRANSPARENT_BELOW) / (1.0 - TRANSPARENT_BELOW), 0.0, 1.0) * MAX_ALPHA * 255.0
    canvas[y0:y1, x0:x1, :3] = LUT[index]
    canvas[y0:y1, x0:x1, 3] = alpha.round().astype(np.uint8)
    return canvas
