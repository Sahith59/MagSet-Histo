"""Load the two selectable models in a background thread and report their status."""
from dataclasses import dataclass
import logging
import threading
import time

import numpy as np
from PIL import Image
import torch

from .bundles import BundleError, BundleSpec, discover, load_class, resolve_weights
from .config import DISCLAIMER, MODEL_IDS, Settings

log = logging.getLogger("breakhis_api")

SMOKE_SIZE = (700, 460)


def resolve_device(requested: str) -> str:
    if requested in ("cuda", "auto") and torch.cuda.is_available():
        return "cuda"
    if requested in ("mps", "auto") and torch.backends.mps.is_available():
        return "mps"
    if requested not in ("auto", "cpu"):
        log.warning("Requested device %s is not available; using the CPU", requested)
    return "cpu"


@dataclass
class Entry:
    id: str
    status: str = "loading"
    detail: str | None = None
    spec: BundleSpec | None = None
    bundle: object | None = None


def smoke_check(bundle):
    """Run one synthetic photo through the bundle to validate shapes and warm up the device."""
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, size=(SMOKE_SIZE[1], SMOKE_SIZE[0], 3), dtype=np.uint8)
    with torch.inference_mode():
        inputs = bundle.preprocess(Image.fromarray(pixels, mode="RGB"))
        gate, subtype = bundle.forward(inputs)
    if tuple(gate.shape) != (1, 2) or tuple(subtype.shape) != (1, 4):
        raise BundleError(f"forward returned shapes {tuple(gate.shape)} and {tuple(subtype.shape)}, not (1, 2) and (1, 4)")
    if not (torch.isfinite(gate).all() and torch.isfinite(subtype).all()):
        raise BundleError("forward returned non-finite logits")
    layers = bundle.cam_layers()
    if not layers or any(len(grid) != 2 or min(grid) < 1 for _, grid in layers.values()):
        raise BundleError("cam_layers must name at least one module with a positive token grid")


class ModelRegistry:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = resolve_device(settings.device)
        self.entries = {model_id: Entry(model_id) for model_id in MODEL_IDS}
        self.lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.settled = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._load_all, name="model-loader", daemon=True)
        self.thread.start()

    def wait(self, timeout=None) -> bool:
        return self.settled.wait(timeout)

    def _set(self, model_id, **changes):
        with self.lock:
            for key, value in changes.items():
                setattr(self.entries[model_id], key, value)

    def _instantiate(self, spec: BundleSpec):
        uni = resolve_weights(self.settings.uni_weights, spec.encoders["uni2h"], "UNI2-h")
        conch = None
        if spec.encoders.get("conch"):
            conch = resolve_weights(self.settings.conch_weights, spec.encoders["conch"], "CONCH")
        bundle = load_class(spec)(spec.folder, uni, conch, self.device)
        smoke_check(bundle)
        return bundle

    def _load_all(self):
        try:
            candidates, problems = discover(self.settings.bundle_dirs)
            for folder, problem in problems:
                log.warning("Ignoring bundle %s: %s", folder.name, problem)
            for model_id in MODEL_IDS:
                self._load_one(model_id, candidates[model_id])
        except Exception as exc:  # the loader thread must always settle, or /api/health would say loading forever
            log.exception("Model loading stopped")
            for entry in self.entries.values():
                if entry.status == "loading":
                    self._set(entry.id, status="unavailable", detail=f"Loading stopped: {type(exc).__name__}")
        finally:
            self.settled.set()

    def _load_one(self, model_id, specs):
        if not specs:
            self._set(model_id, status="unavailable", detail="No model bundle was found for this model.")
            return
        failures = []
        for spec in specs:
            self._set(model_id, spec=spec)
            started = time.perf_counter()
            try:
                bundle = self._instantiate(spec)
            except Exception as exc:
                log.warning("Bundle %s failed to load: %s", spec.folder.name, exc)
                failures.append(f"{spec.folder.name}: {exc}")
                continue
            note = f"Loaded {spec.folder.name} on {self.device} in {time.perf_counter() - started:.1f} s."
            if failures:
                note += " Preferred bundle failed: " + "; ".join(failures)
            self._set(model_id, status="ready", bundle=bundle, detail=note)
            log.info("%s ready: %s", model_id, note)
            return
        self._set(model_id, status="unavailable", spec=specs[0], detail="; ".join(failures))

    def health(self) -> dict:
        with self.lock:
            models = [{"id": e.id, "status": e.status, "detail": e.detail} for e in self.entries.values()]
        status = "ok" if all(m["status"] == "ready" for m in models) else "degraded"
        return {"status": status, "device": self.device, "models": models}

    def cards(self) -> list:
        with self.lock:
            entries = list(self.entries.values())
        cards = []
        for entry in entries:
            if entry.spec is None:  # no bundle at all: listed as unavailable in /api/health only
                continue
            card = dict(entry.spec.card)
            limitations = list(card.get("limitations", []))
            if DISCLAIMER not in limitations:
                limitations.insert(0, DISCLAIMER)
            cards.append({**card, "id": entry.id, "limitations": limitations, "status": entry.status})
        return cards

    def ready(self, model_id):
        with self.lock:
            entry = self.entries.get(model_id)
            if entry is None:
                return None, None, "unknown"
            return entry.bundle, entry.spec, entry.status
