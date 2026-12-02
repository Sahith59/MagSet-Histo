import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from safetensors.torch import save_file
import torch
from torch import nn

from breakhis_api.interim import bundle as interim_bundle
from breakhis_api.interim.heads import ProbeHeads, fused_logits, single_logits


def random_heads(width, seed):
    generator = torch.Generator().manual_seed(seed)
    heads = ProbeHeads(width)
    with torch.no_grad():
        heads.mean.copy_(torch.randn(width, generator=generator))
        heads.scale.copy_(torch.rand(width, generator=generator) + 0.5)
        for parameter in heads.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    return heads.eval()


def reference(heads, x):
    """magset NativeSpace.transform + sklearn predict_proba, in numpy float64."""
    mean, scale = heads.mean.double().numpy(), heads.scale.double().numpy()
    z = (x - mean) / scale
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    as_numpy = lambda tensor: tensor.detach().double().numpy()  # noqa: E731
    gate = z @ as_numpy(heads.gate.weight).T + as_numpy(heads.gate.bias)
    sub = z @ as_numpy(heads.subtype.weight).T + as_numpy(heads.subtype.bias)
    p_sub = np.exp(sub - sub.max(1, keepdims=True))
    return 1 / (1 + np.exp(-gate[:, 0])), p_sub / p_sub.sum(1, keepdims=True)


def probabilities(logits):
    gate, subtype = logits
    return torch.softmax(gate.double(), 1)[:, 1].numpy(), torch.softmax(subtype.double(), 1).numpy()


def test_single_heads_match_the_numpy_reference_and_are_batch_independent():
    heads = random_heads(16, 0)
    x = np.random.default_rng(1).normal(size=(5, 16))
    with torch.no_grad():
        pm, ps = probabilities(single_logits(heads, torch.as_tensor(x, dtype=torch.float32)))
        pm1, ps1 = probabilities(single_logits(heads, torch.as_tensor(x[2:3], dtype=torch.float32)))
    ref_pm, ref_ps = reference(heads, x)
    assert np.abs(pm - ref_pm).max() < 1e-5 and np.abs(ps - ref_ps).max() < 1e-5
    assert np.abs(pm[2] - pm1[0]) < 1e-6 and np.abs(ps[2] - ps1[0]).max() < 1e-6


def test_fused_logits_reproduce_the_h1_probability_average():
    uni, conch = random_heads(16, 2), random_heads(8, 3)
    rng = np.random.default_rng(4)
    xu, xc = rng.normal(size=(6, 16)), rng.normal(size=(6, 8))
    with torch.no_grad():
        pm, ps = probabilities(fused_logits(uni, conch, torch.as_tensor(xu, dtype=torch.float32),
                                            torch.as_tensor(xc, dtype=torch.float32)))
    (u_pm, u_ps), (c_pm, c_ps) = reference(uni, xu), reference(conch, xc)
    assert np.abs(pm - (0.8 * u_pm + 0.2 * c_pm)).max() < 1e-5
    assert np.abs(ps - (0.65 * u_ps + 0.35 * c_ps)).max() < 1e-5


class StubEncoder(nn.Module):
    """Stands in for UNI2-h / CONCH: patch tokens, a CLS token and a norm1-like module."""

    def __init__(self, width, grid):
        super().__init__()
        self.grid, self.width = grid, width
        self.proj = nn.Linear(3, width)
        self.blocks = [SimpleNamespace(norm1=nn.Identity())]
        self.visual = SimpleNamespace(trunk=SimpleNamespace(norm=self.blocks[0].norm1))

    def forward(self, pixels):
        pooled = nn.functional.adaptive_avg_pool2d(pixels, self.grid).flatten(2).transpose(1, 2)
        tokens = self.blocks[0].norm1(torch.cat([pooled.mean(1, keepdim=True), pooled], 1))
        return self.proj(tokens.mean(1))

    def encode_image(self, pixels, normalize, proj_contrast):
        assert normalize is False and proj_contrast is False
        return self(pixels)


@pytest.fixture
def stub_encoders(monkeypatch):
    def shared(kind, weights, device):
        if kind == "uni":
            return StubEncoder(1536, (16, 16))
        return StubEncoder(512, (28, 28)), lambda image: torch.zeros(3, 448, 448)
    monkeypatch.setattr(interim_bundle.encoders, "shared", shared)


@pytest.mark.parametrize("model_id", ["uni2h", "uni2h-conch"])
def test_interim_bundle_implements_the_contract(tmp_path, stub_encoders, model_id):
    tensors = {f"uni.{k}": v for k, v in random_heads(1536, 5).state_dict().items()}
    if model_id == "uni2h-conch":
        tensors.update({f"conch.{k}": v for k, v in random_heads(512, 6).state_dict().items()})
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp_path / "heads.safetensors"))
    (tmp_path / "bundle.json").write_text(json.dumps({"id": model_id}))
    bundle = interim_bundle.InterimBundle(tmp_path, tmp_path / "uni.bin", tmp_path / "conch.bin", "cpu")
    inputs = bundle.preprocess(Image.new("RGB", (700, 460), (120, 40, 90)))
    assert inputs["uni"].shape == (1, 3, 224, 224)
    assert ("conch" in inputs) == (model_id == "uni2h-conch")
    gate, subtype = bundle.forward(inputs)
    assert gate.shape == (1, 2) and subtype.shape == (1, 4)
    assert set(bundle.cam_layers()) == ({"uni2h"} if model_id == "uni2h" else {"uni2h", "conch"})
    assert bundle.cam_box(700, 460) == (120.0, 0.0, 580.0, 460.0)
