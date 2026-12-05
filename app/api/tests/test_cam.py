import numpy as np
import pytest
import torch
from torch import nn

from breakhis_api.cam import explain_target, record_tokens, token_grid
from breakhis_api.colormap import LUT, overlay_rgba

GRID = (4, 4)
PATCH = 8


class AttentionViT(nn.Module):
    """Patch tokens behind a CLS and two register tokens; a query attends over all tokens by redness.

    Logit 0 reads the attended red channel and logit 1 the attended green channel.
    """

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 3, PATCH, PATCH, bias=False)
        with torch.no_grad():
            self.patch.weight.zero_()
            for c in range(3):
                self.patch.weight[c, c] = 1.0 / PATCH ** 2
        self.prefix = nn.Parameter(torch.zeros(1, 3, 3))
        self.norm1 = nn.Identity()
        self.query = nn.Parameter(torch.tensor([[[1.0, 0.0, 0.0]]]))
        self.head = nn.Linear(3, 2, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

    def forward(self, x):
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        tokens = self.norm1(torch.cat([self.prefix.expand(len(x), -1, -1), tokens], 1))
        weights = torch.softmax((self.query * tokens).sum(-1), dim=1)
        pooled = (weights[..., None] * tokens).sum(1)
        return self.head(pooled)


def two_squares():
    image = torch.zeros(1, 3, GRID[0] * PATCH, GRID[1] * PATCH)
    image[0, 0, :PATCH, :PATCH] = 1.0          # red patch at grid (0, 0)
    image[0, 1, -PATCH:, -PATCH:] = 1.0        # green patch at grid (3, 3)
    return image


@pytest.mark.parametrize("method", ["gradcam", "gradcam++"])
@pytest.mark.parametrize("target, hot, cold", [(0, (0, 0), (3, 3)), (1, (3, 3), (0, 0))])
def test_cam_highlights_the_region_that_drives_the_logit(method, target, hot, cold):
    model = AttentionViT().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layers = {"tokens": (model.norm1, GRID)}
    with torch.enable_grad(), record_tokens(layers) as captured:
        logits = model(two_squares())
    cam = explain_target(logits[0, target], captured, layers, method)
    assert cam.shape == GRID
    assert np.unravel_index(cam.argmax(), cam.shape) == hot
    assert cam[hot] == pytest.approx(1.0)
    assert cam[cold] < 0.1
    assert cam.min() >= 0.0 and cam.max() <= 1.0


def test_recording_does_not_change_the_forward_values():
    model = AttentionViT().eval()
    with torch.no_grad():
        plain = model(two_squares())
    with torch.enable_grad(), record_tokens({"t": (model.norm1, GRID)}):
        recorded = model(two_squares())
    assert torch.equal(plain, recorded.detach())
    assert not model.norm1._forward_hooks


def test_token_grid_drops_prefix_tokens_and_accepts_layouts():
    patches = torch.arange(16 * 2, dtype=torch.float32).reshape(1, 16, 2)
    with_prefix = torch.cat([torch.full((1, 9, 2), -1.0), patches], 1)
    expected = patches[0].reshape(4, 4, 2)
    assert torch.equal(token_grid(with_prefix, GRID), expected)
    assert torch.equal(token_grid(with_prefix.transpose(0, 1), GRID), expected)
    assert torch.equal(token_grid(expected.permute(2, 0, 1)[None], GRID), expected)
    assert torch.equal(token_grid(expected[None], GRID), expected)
    with pytest.raises(ValueError):
        token_grid(torch.zeros(1, 10, 2), GRID)


def ramp_tokens(count, prefix=1):
    tokens = torch.zeros(1, prefix + count, 2)
    tokens[0, prefix:, :] = torch.linspace(0.0, 1.0, count)[:, None]
    return tokens.requires_grad_(True)


def test_layers_on_different_grids_are_combined_on_the_first_grid():
    acts = {"a": [ramp_tokens(16)], "b": [ramp_tokens(64)]}
    target = acts["a"][0][:, 1:].sum() + acts["b"][0][:, 1:].sum()
    layers = {"a": (None, (4, 4)), "b": (None, (8, 8))}
    cam = explain_target(target, acts, layers, "gradcam")
    assert cam.shape == (4, 4)
    assert cam[3, 3] == pytest.approx(1.0) and cam[0, 0] == pytest.approx(0.0)


def test_a_flat_map_carries_no_evidence():
    acts = {"a": [torch.ones(1, 17, 2, requires_grad=True)]}
    cam = explain_target(acts["a"][0][:, 1:].sum(), acts, {"a": (None, (4, 4))}, "gradcam")
    assert np.all(cam == 0.0)


def test_repeated_calls_of_a_layer_add_their_gradient_paths():
    tap = nn.Identity()
    tokens = torch.zeros(1, 17, 2)
    tokens[0, 1, 0] = 1.0    # grid (0, 0) carries channel 0
    tokens[0, 16, 1] = 1.0   # grid (3, 3) carries channel 1
    layers = {"t": (tap, GRID)}
    with torch.enable_grad(), record_tokens(layers) as captured:
        first, second = tap(tokens), tap(tokens)
        target = first[:, 1:, 0].sum() + second[:, 1:, 1].sum()
    cam = explain_target(target, captured, layers, "gradcam")
    assert len(captured["t"]) == 2
    assert cam[0, 0] == pytest.approx(1.0) and cam[3, 3] == pytest.approx(1.0)


def test_a_layer_run_on_different_inputs_is_refused():
    tap = nn.Identity()
    layers = {"t": (tap, GRID)}
    with torch.enable_grad(), record_tokens(layers) as captured:
        target = tap(torch.zeros(1, 17, 2)).sum() + tap(torch.ones(1, 17, 2)).sum()
    with pytest.raises(ValueError):
        explain_target(target, captured, layers, "gradcam")


def test_overlay_colours_the_whole_encoder_box_and_nothing_outside_it():
    grid = np.zeros((4, 4))
    grid[0, 0] = 1.0
    rgba = overlay_rgba(grid, (70, 46), (12, 0, 58, 46))
    assert rgba.shape == (46, 70, 4) and rgba.dtype == np.uint8
    assert rgba[:, :12, 3].max() == 0 and rgba[:, 58:, 3].max() == 0
    assert rgba[:, 12:58, 3].min() == 255
    hot, cold = rgba[2, 14, :3].astype(int), rgba[40, 50, :3].astype(int)
    assert hot[0] > 120 and hot[2] < 60
    assert cold[2] > 120 and cold[0] < 10


def test_colormap_is_matplotlib_jet():
    assert LUT.shape == (256, 3)
    assert tuple(LUT[0]) == (0, 0, 128) and tuple(LUT[-1]) == (128, 0, 0)
    middle = LUT[128].astype(int)
    assert middle[1] == 255 and abs(middle[0] - middle[2]) < 40
