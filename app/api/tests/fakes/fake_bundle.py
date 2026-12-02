"""A weight-free bundle with a tiny ViT-like encoder, used to test the service without licensed weights.

Red photos are malignant; the dominant channel picks the subtype. A `mode.txt` file in the bundle folder
switches on failure modes: fail_init, fail_forward, no_grad.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

GRID = (4, 4)
SIDE = 32


class TinyViT(nn.Module):
    def __init__(self):
        super().__init__()
        patch = SIDE // GRID[0]
        self.patch = nn.Conv2d(3, 3, kernel_size=patch, stride=patch, bias=False)
        with torch.no_grad():
            self.patch.weight.zero_()
            for channel in range(3):
                self.patch.weight[channel, channel] = 1.0 / (patch * patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, 3))
        self.tokens = nn.Identity()
        self.gate = nn.Linear(3, 2)
        self.subtype = nn.Linear(3, 4)
        with torch.no_grad():
            self.gate.weight.copy_(torch.tensor([[0.0, 0.0, 0.0], [6.0, -3.0, -3.0]]))
            self.gate.bias.zero_()
            self.subtype.weight.copy_(torch.tensor([[4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0], [-1.0, -1.0, -1.0]]))
            self.subtype.bias.zero_()

    def forward(self, pixels):
        tokens = self.patch(pixels).flatten(2).transpose(1, 2)
        tokens = self.tokens(torch.cat([self.cls.expand(len(tokens), -1, -1), tokens], dim=1))
        pooled = tokens[:, 1:].mean(dim=1)
        return self.gate(pooled), self.subtype(pooled)


class FakeBundle:
    def __init__(self, folder: Path, uni_weights: Path, conch_weights: Path | None, device: str):
        mode_file = Path(folder) / "mode.txt"
        self.mode = mode_file.read_text().strip() if mode_file.is_file() else "ok"
        if self.mode == "fail_init":
            raise RuntimeError("simulated loading failure")
        self.device = device
        self.model = TinyViT().eval().to(device)

    def preprocess(self, image):
        tensor = torch.as_tensor(list(image.convert("RGB").resize((SIDE, SIDE)).getdata()), dtype=torch.float32)
        return {"pixels": (tensor / 255.0).reshape(SIDE, SIDE, 3).permute(2, 0, 1)[None].to(self.device)}

    def forward(self, inputs):
        if self.mode == "fail_forward" and torch.is_grad_enabled():
            raise RuntimeError("simulated forward failure")
        if self.mode == "no_grad":
            with torch.no_grad():
                return self.model(inputs["pixels"])
        return self.model(inputs["pixels"])

    def cam_layers(self):
        return {"tiny": (self.model.tokens, GRID)}


def batch_forward(bundle: FakeBundle, images):
    """Score several photos in one batch (used to check batch independence)."""
    pixels = torch.cat([bundle.preprocess(image)["pixels"] for image in images])
    gate, subtype = bundle.forward({"pixels": pixels})
    return F.softmax(gate, 1)[:, 1], F.softmax(subtype, 1)
