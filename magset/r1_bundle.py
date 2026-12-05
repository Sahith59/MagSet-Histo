"""breakhis-app-bundle-v1 loader for the R1 adapted UNI2-h (optionally + frozen CONCH) dual-step model.

The folder holds bundle.json and the trainable tensors only (LoRA / unfrozen blocks, final norm, heads).
The licensed encoder weights are supplied by the backend at load time and verified by SHA-256.
"""
import json
from pathlib import Path

import torch

from magset.native_fields import CONCH_SHA256, UNI_SHA256, digest
from magset.r1_adapt import CONCH_GRID, UNI_GRID, build_conch, build_model, build_uni, clean_work, to_field

FORMAT = "breakhis-app-bundle-v1"


class Bundle:
    def __init__(self, folder, uni_weights, conch_weights=None, device="cpu"):
        folder = Path(folder)
        config = read_config(folder)
        needs_conch = config["encoders"]["conch"] is not None
        if needs_conch and conch_weights is None:
            raise ValueError("This bundle needs the CONCH weights")
        if digest(uni_weights) != UNI_SHA256 or (needs_conch and digest(conch_weights) != CONCH_SHA256):
            raise ValueError("Encoder weights do not match the bundle's SHA-256")
        self._setup(folder, config, build_uni(uni_weights), build_conch(conch_weights) if needs_conch else None, device)

    @classmethod
    def from_modules(cls, folder, uni_vit, conch_visual=None, device="cpu"):
        bundle = cls.__new__(cls)
        bundle._setup(Path(folder), read_config(Path(folder)), uni_vit, conch_visual, device)
        return bundle

    def _setup(self, folder, config, uni_vit, conch_visual, device):
        self.config, self.device = config, torch.device(device)
        self.threshold = float(config["threshold"])
        model = build_model(config["r1"]["recipe"], uni_vit, conch_visual)
        state = torch.load(folder / config["r1"]["state"], map_location="cpu", weights_only=True)
        if set(state) != set(model.trainable()):
            raise ValueError("Bundle tensors do not match the recipe's trainable parameters")
        model.load_state_dict(state, strict=False)
        model.uni.tap.enabled = True
        if model.conch is not None:
            model.conch.tap.enabled = True
        self.model = model.to(self.device).eval()

    def preprocess(self, image):
        field = torch.from_numpy(to_field(image)).unsqueeze(0)
        return {"work": clean_work(field)}

    def forward(self, inputs):
        return self.model(inputs["work"].to(self.device))

    def cam_layers(self):
        layers = {"uni2h": (self.model.uni.tap, UNI_GRID)}
        if self.model.conch is not None:
            layers["conch"] = (self.model.conch.tap, CONCH_GRID)
        return layers


def read_config(folder):
    config = json.loads((folder / "bundle.json").read_text())
    if config.get("format") != FORMAT:
        raise ValueError("Not a " + FORMAT + " folder")
    return config
