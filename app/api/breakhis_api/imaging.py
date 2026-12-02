"""Decode and validate one uploaded photo; encode previews and heatmap overlays."""
import base64
from dataclasses import dataclass, field
from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import MAX_PIXELS, MIN_SIDE, PREVIEW_LONG_SIDE
from .errors import ApiError

Image.MAX_IMAGE_PIXELS = MAX_PIXELS
PREVIEW_JPEG_QUALITY = 88
BREAKHIS_SIZES = {(700, 460), (700, 456)}


@dataclass
class DecodedImage:
    rgb: Image.Image
    format: str
    warnings: list = field(default_factory=list)

    @property
    def size(self):
        return self.rgb.size


def sniff(head: bytes):
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if head.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return "TIFF"
    return None


def _to_rgb(image, notes):
    if image.mode == "RGB":
        return image
    if image.mode in ("I;16", "I;16B", "I;16L", "I;16N"):
        notes.append("The 16-bit photo was reduced to 8 bits per channel.")
        return Image.fromarray((np.asarray(image, dtype=np.float32) / 257.0).round().astype(np.uint8)).convert("RGB")
    if image.mode in ("I", "F"):
        values = np.asarray(image, dtype=np.float32)
        peak = float(values.max()) if values.size else 0.0
        notes.append("The high bit-depth photo was rescaled to 8 bits per channel.")
        scaled = values / peak * 255.0 if peak > 0 else np.zeros_like(values)
        return Image.fromarray(scaled.clip(0, 255).round().astype(np.uint8)).convert("RGB")
    if image.mode == "P" and "transparency" in image.info:
        image = image.convert("RGBA")
    if image.mode in ("RGBA", "LA", "PA", "RGBa", "La"):
        notes.append("The transparency channel was removed by placing the photo on white.")
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(canvas, rgba).convert("RGB")
    if image.mode in ("L", "1"):
        notes.append("The photo is grayscale; the models were fit on color H&E photos.")
    return image.convert("RGB")


def decode_image(data: bytes) -> DecodedImage:
    kind = sniff(data[:16])
    if kind is None:
        raise ApiError("unsupported_media", "Only PNG, JPEG and TIFF photos are accepted.")
    notes = []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(BytesIO(data), formats=[kind])
            width, height = image.size
            if width * height > MAX_PIXELS:
                raise ApiError("too_large", f"The photo has {width * height / 1e6:.1f} megapixels; the limit is 40.")
            if min(width, height) < MIN_SIDE:
                raise ApiError("invalid_image", f"The photo is smaller than {MIN_SIDE} pixels on one side.")
            if getattr(image, "n_frames", 1) > 1:
                notes.append("The file has several pages or frames; only the first was analyzed.")
            image.load()
            image = ImageOps.exif_transpose(image)
            rgb = _to_rgb(image, notes)
            rgb.load()
    except ApiError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ApiError("too_large", "The photo exceeds the 40 megapixel limit.") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        raise ApiError("invalid_image", f"The {kind} file could not be decoded ({type(exc).__name__}).") from None
    if rgb.size not in BREAKHIS_SIZES:
        notes.append(f"This photo is {rgb.size[0]}x{rgb.size[1]} pixels. The models were fit on 700x460 BreakHis "
                     "photos (40x-400x); accuracy on other sizes, scanners or labs is unknown.")
    return DecodedImage(rgb=rgb, format=kind, warnings=notes)


def preview_of(rgb: Image.Image) -> Image.Image:
    width, height = rgb.size
    scale = min(1.0, PREVIEW_LONG_SIDE / max(width, height))
    if scale >= 1.0:
        return rgb.copy()
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return rgb.resize(size, Image.Resampling.LANCZOS)


def jpeg_data_url(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=PREVIEW_JPEG_QUALITY, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def png_data_url(rgba: np.ndarray) -> str:
    buffer = BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG", optimize=False, compress_level=6)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
