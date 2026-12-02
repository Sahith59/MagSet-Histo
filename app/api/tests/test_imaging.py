from io import BytesIO

from PIL import Image
import pytest

from breakhis_api.errors import ApiError
from breakhis_api.imaging import decode_image, preview_of, sniff
from helpers import png_bytes


def encoded(image, fmt, **options):
    buffer = BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


@pytest.mark.parametrize("fmt, kind", [("PNG", "PNG"), ("JPEG", "JPEG"), ("TIFF", "TIFF")])
def test_accepted_formats_decode_to_rgb(fmt, kind):
    decoded = decode_image(encoded(Image.new("RGB", (700, 460), (200, 100, 150)), fmt))
    assert decoded.format == kind and decoded.rgb.mode == "RGB" and decoded.size == (700, 460)
    assert decoded.warnings == []


def test_sniffing_ignores_extensions_and_rejects_other_formats():
    assert sniff(png_bytes()[:16]) == "PNG"
    assert sniff(b"GIF89a") is None and sniff(b"BM") is None and sniff(b"") is None
    with pytest.raises(ApiError) as caught:
        decode_image(encoded(Image.new("RGB", (64, 64)), "BMP"))
    assert caught.value.code == "unsupported_media"


def test_transparency_grayscale_and_size_produce_warnings():
    rgba = Image.new("RGBA", (800, 600), (255, 0, 0, 0))
    decoded = decode_image(encoded(rgba, "PNG"))
    assert decoded.rgb.getpixel((0, 0)) == (255, 255, 255)
    assert any("transparency" in w for w in decoded.warnings)
    assert any("800x600" in w for w in decoded.warnings)
    gray = decode_image(encoded(Image.new("L", (700, 460), 128), "PNG"))
    assert any("grayscale" in w for w in gray.warnings)


def test_sixteen_bit_photo_is_scaled_not_clipped():
    image = Image.new("I;16", (700, 460), 65535)
    decoded = decode_image(encoded(image, "PNG"))
    assert decoded.rgb.getpixel((0, 0)) == (255, 255, 255)
    assert any("16-bit" in w for w in decoded.warnings)


def test_multi_page_tiff_uses_the_first_page():
    pages = [Image.new("RGB", (700, 460), color) for color in ((255, 0, 0), (0, 255, 0))]
    data = encoded(pages[0], "TIFF", save_all=True, append_images=pages[1:])
    decoded = decode_image(data)
    assert decoded.rgb.getpixel((0, 0)) == (255, 0, 0)
    assert any("first" in w for w in decoded.warnings)


def test_exif_orientation_is_applied():
    image = Image.new("RGB", (700, 460), (10, 20, 30))
    exif = image.getexif()
    exif[0x0112] = 6
    decoded = decode_image(encoded(image, "JPEG", exif=exif.tobytes()))
    assert decoded.size == (460, 700)


def test_preview_long_side_is_at_most_1024():
    assert preview_of(Image.new("RGB", (4000, 3000))).size == (1024, 768)
    assert preview_of(Image.new("RGB", (700, 460))).size == (700, 460)
