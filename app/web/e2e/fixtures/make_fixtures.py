"""Generate synthetic, H&E-coloured placeholder photos for mock mode and tests.

These are procedural noise, not tissue: no patient data is involved.
Run: python3 make_fixtures.py  (needs Pillow and NumPy)
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).parent
W, H = 700, 460


def synthetic_field(seed: int, nuclei: int, lumen: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = np.array([232, 178, 202], dtype=np.float32)
    noise = rng.normal(0, 1, (H // 10, W // 10, 1)).repeat(10, 0).repeat(10, 1)
    field = np.clip(base + noise * np.array([10, 16, 12]), 0, 255).astype(np.uint8)
    image = Image.fromarray(field).filter(ImageFilter.GaussianBlur(6))
    draw = ImageDraw.Draw(image)
    for _ in range(lumen):
        x, y = rng.integers(0, W), rng.integers(0, H)
        rx, ry = rng.integers(25, 70), rng.integers(18, 50)
        draw.ellipse((x - rx, y - ry, x + rx, y + ry), fill=(246, 238, 242))
    for _ in range(140):
        x, y = rng.integers(0, W), rng.integers(0, H)
        dx, dy = rng.integers(-60, 60), rng.integers(-12, 12)
        draw.line((x, y, x + dx, y + dy), fill=(214, 140, 178), width=int(rng.integers(2, 5)))
    image = image.filter(ImageFilter.GaussianBlur(1.5))
    draw = ImageDraw.Draw(image)
    for _ in range(nuclei):
        x, y = rng.integers(0, W), rng.integers(0, H)
        rx, ry = rng.integers(4, 9), rng.integers(3, 7)
        shade = rng.integers(-18, 18)
        draw.ellipse((x - rx, y - ry, x + rx, y + ry), fill=(int(88 + shade), int(52 + shade), int(128 + shade)))
    return image.filter(ImageFilter.GaussianBlur(0.8))


if __name__ == "__main__":
    synthetic_field(11, 900, 6).save(OUT / "synthetic-dense.png")
    synthetic_field(23, 380, 14).convert("RGB").save(OUT / "synthetic-glandular.jpg", quality=90)
    synthetic_field(37, 1400, 3).save(OUT / "synthetic-crowded.png")
    synthetic_field(41, 600, 9).save(OUT / "synthetic-field.tif")
    (OUT / "notes.txt").write_text("Not an image. Used to test the unsupported-type path.\n")
    print("wrote fixtures to", OUT)
