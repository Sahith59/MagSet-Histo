"""Shared test helpers (imported by conftest and the test modules)."""
from io import BytesIO

from PIL import Image

RECALL = {"benign": 0.8, "ductal": 0.9, "lobular": 0.3, "mucinous": 0.2, "papillary": 0.1}


def card(name):
    return {"name": name, "encoders": ["UNI2-h"], "summary": "Fake model for tests.",
            "architecture": [{"step": "Encoder", "detail": "Tiny ViT-like module."}],
            "evaluation": {"protocol": "none", "unit": "photo", "splits": 10, "five_category_accuracy": 0.5,
                           "binary_accuracy": 0.9, "macro_f1": 0.4, "per_class_recall": dict(RECALL),
                           "sd_five_category": 0.05, "notes": ["fake"]},
            "limitations": ["Fake."]}


def png_bytes(color=(220, 30, 30), size=(700, 460), mode="RGB", fmt="PNG"):
    buffer = BytesIO()
    Image.new(mode, size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def post_photo(client, data, model_id="uni2h-conch", filename="photo.png", content_type="image/png", **fields):
    form = {"model_id": model_id, **{k: str(v) for k, v in fields.items()}}
    return client.post("/api/predict", data=form, files={"file": (filename, data, content_type)})
