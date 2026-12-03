"""Jet colormap and RGBA heatmap overlays in the classic Grad-CAM style, without matplotlib."""
import numpy as np
import torch
from torch.nn import functional as F

# matplotlib's "jet" segment data (position, value) per channel: dark blue (0) through cyan, yellow, red, dark red (1).
JET_SEGMENTS = (
    ((0.0, 0.0), (0.35, 0.0), (0.66, 1.0), (0.89, 1.0), (1.0, 0.5)),
    ((0.0, 0.0), (0.125, 0.0), (0.375, 1.0), (0.64, 1.0), (0.91, 0.0), (1.0, 0.0)),
    ((0.0, 0.5), (0.11, 1.0), (0.34, 1.0), (0.65, 0.0), (1.0, 0.0)),
)


def _lut():
    grid = np.linspace(0.0, 1.0, 256)
    channels = [np.interp(grid, [p for p, _ in seg], [v for _, v in seg]) for seg in JET_SEGMENTS]
    return (np.stack(channels, axis=1) * 255.0).round().astype(np.uint8)


LUT = _lut()


def resize_grid(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    tensor = torch.as_tensor(np.ascontiguousarray(grid), dtype=torch.float32)[None, None]
    resized = F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
    return resized[0, 0].clamp_(0.0, 1.0).numpy()


def overlay_rgba(grid: np.ndarray, size: tuple, box: tuple) -> np.ndarray:
    """Jet-colour a 0..1 grid over `box` (x0, y0, x1, y1 in preview pixels) of a transparent canvas of `size` (w, h).

    The box is fully opaque, as in the reference show_cam_on_image; the viewer's opacity sets the blend with the photo.
    """
    width, height = size
    x0, y0, x1, y1 = box
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    if x1 <= x0 or y1 <= y0:
        return canvas
    values = resize_grid(grid, y1 - y0, x1 - x0)
    index = np.clip((values * 255.0).round().astype(np.int64), 0, 255)
    canvas[y0:y1, x0:x1, :3] = LUT[index]
    canvas[y0:y1, x0:x1, 3] = 255
    return canvas
