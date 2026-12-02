"""InterimBundle: the breakhis-app-bundle-v1 class for the interim UNI2-h and UNI2-h + CONCH models."""
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from . import encoders
from .heads import CONCH_WIDTH, UNI_WIDTH, ProbeHeads, fused_logits, single_logits

HEADS_FILE = "heads.safetensors"


def load_heads(folder: Path, prefix: str, width: int, device: str) -> ProbeHeads:
    state = load_file(str(folder / HEADS_FILE), device="cpu")
    heads = ProbeHeads(width)
    heads.load_state_dict({k[len(prefix) + 1:]: v.float() for k, v in state.items() if k.startswith(prefix + ".")},
                          strict=True)
    heads = heads.eval().to(device)
    for parameter in heads.parameters():
        parameter.requires_grad_(False)
    return heads


class InterimBundle:
    def __init__(self, folder: Path, uni_weights: Path, conch_weights: Path | None, device: str):
        folder = Path(folder)
        self.id = json.loads((folder / "bundle.json").read_text())["id"]
        self.device = device
        self.uni = encoders.shared("uni", uni_weights, device)
        self.uni_transform = encoders.uni_transform()
        self.uni_heads = load_heads(folder, "uni", UNI_WIDTH, device)
        self.conch = None
        if self.id == "uni2h-conch":
            if conch_weights is None:
                raise ValueError("The UNI2-h + CONCH bundle needs CONCH weights")
            self.conch, self.conch_transform = encoders.shared("conch", conch_weights, device)
            self.conch_heads = load_heads(folder, "conch", CONCH_WIDTH, device)

    def preprocess(self, image):
        rgb = image.convert("RGB")
        inputs = {"uni": self.uni_transform(rgb)[None].to(self.device)}
        if self.conch is not None:
            inputs["conch"] = self.conch_transform(rgb)[None].to(self.device)
        return inputs

    def features(self, inputs):
        uni = self.uni(inputs["uni"])
        if self.conch is None:
            return uni, None
        return uni, self.conch.encode_image(inputs["conch"], normalize=False, proj_contrast=False)

    def logits_from_features(self, uni, conch=None):
        if self.conch is None:
            return single_logits(self.uni_heads, uni)
        return fused_logits(self.uni_heads, self.conch_heads, uni, conch)

    def forward(self, inputs):
        return self.logits_from_features(*self.features(inputs))

    def cam_layers(self):
        layers = {"uni2h": (self.uni.blocks[-1].norm1, encoders.UNI_GRID)}
        if self.conch is not None:
            layers["conch"] = (self.conch.visual.trunk.norm, encoders.CONCH_GRID)
        return layers

    def cam_box(self, width, height):
        """Both encoders resize the short side and center-crop a square, so they see the central square."""
        side = min(width, height)
        left, top = (width - side) / 2, (height - side) / 2
        return left, top, left + side, top + side
