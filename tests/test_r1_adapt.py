import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is optional for lightweight checks")
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from magset.r1_adapt import (RECIPES, LoRALinear, augmented_work, build_model, clean_work, conch_view, decide,
                             dual_loss, lang_split, sample_weights, stain_jitter, to_field, uni_view)
from magset.r1_bundle import Bundle

WIDTH = 1536


class FakeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.proj = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, -1)
        return self.proj(torch.softmax(q @ k.transpose(1, 2) / WIDTH ** .5, -1) @ v)


class FakeMlp(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(WIDTH, 2 * hidden), nn.Linear(hidden, WIDTH)

    def forward(self, x):
        a, b = self.fc1(x).chunk(2, -1)
        return self.fc2(F.silu(a) * b)


class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.attn, self.norm2, self.mlp = nn.LayerNorm(WIDTH), FakeAttention(), nn.LayerNorm(WIDTH), FakeMlp()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class FakePatches(nn.Module):
    def __init__(self, width, patch):
        super().__init__()
        self.proj = nn.Conv2d(3, width, patch, patch)

    def forward(self, x):
        return self.proj(x).permute(0, 2, 3, 1)


class FakeUni(nn.Module):
    """Same attribute interface as the timm UNI2-h model, tiny depth."""

    def __init__(self, depth=3):
        super().__init__()
        self.patch_embed = FakePatches(WIDTH, 14)
        self.prefix = nn.Parameter(torch.randn(1, 9, WIDTH) * .02)
        self.patch_drop, self.norm_pre = nn.Identity(), nn.Identity()
        self.blocks = nn.ModuleList(FakeBlock() for _ in range(depth))
        self.norm = nn.LayerNorm(WIDTH)

    def _pos_embed(self, x):
        return torch.cat([self.prefix.expand(len(x), -1, -1), x.flatten(1, 2)], 1)


class FakeConchTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.patches, self.cls = FakePatches(768, 16), nn.Parameter(torch.randn(1, 1, 768) * .02)

    def forward(self, x):
        tokens = self.patches(x).flatten(1, 2)
        return torch.cat([self.cls.expand(len(x), -1, -1), tokens], 1)


class FakePool(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(768, 512)

    def forward(self, tokens):
        return self.proj(tokens.mean(1, keepdim=True))


class FakeConch(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk, self.attn_pool_contrast, self.ln_contrast = FakeConchTrunk(), FakePool(), nn.LayerNorm(512)


def tiny(name, **change):
    return {**RECIPES[name], "blocks": min(RECIPES[name]["blocks"], 2), **change}


def fields(n, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (n, 23, 35, 3)).astype(np.float32)
    smooth = F.interpolate(torch.from_numpy(base).permute(0, 3, 1, 2), size=(460, 700), mode="bilinear")
    return smooth.permute(0, 2, 3, 1).round().clamp(0, 255).to(torch.uint8)


class R1AdaptTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_lora_starts_as_the_frozen_layer_and_trains_only_the_low_rank_factors(self):
        base = nn.Linear(16, 24)
        lora = LoRALinear(base, 4, 8)
        x = torch.randn(5, 16)
        torch.testing.assert_close(lora(x), base(x))
        self.assertEqual({k for k, p in lora.named_parameters() if p.requires_grad}, {"down.weight", "up.weight"})

    def test_views_have_the_encoder_input_shapes(self):
        work = clean_work(fields(2))
        self.assertEqual(tuple(work.shape), (2, 3, 448, 682))
        self.assertEqual(tuple(uni_view(work).shape), (2, 3, 224, 336))
        self.assertEqual(tuple(conch_view(work).shape), (2, 3, 448, 448))

    def test_zero_stain_jitter_keeps_the_pixels(self):
        x = fields(2).permute(0, 3, 1, 2).float() / 255
        torch.testing.assert_close(stain_jitter(x, 0., 0., None), x, atol=1e-4, rtol=0)

    def test_augmentation_without_zoom_rotation_or_colour_is_a_flip_of_the_clean_view(self):
        recipe = dict(RECIPES["l4"], zoom=(1., 1.), rotate=0., stain=(0., 0.), color=0.)
        batch = fields(4, seed=1)
        out, clean = augmented_work(batch, recipe, torch.Generator().manual_seed(3)), clean_work(batch)
        self.assertTrue(((out >= 0) & (out <= 1)).all())
        for i in range(4):
            error = min((out[i] - (clean[i].flip(d) if d else clean[i])).abs().mean().item() for d in ((), (-1,), (-2,), (-2, -1)))
            self.assertLess(error, .01)

    def test_to_field_crops_to_the_breakhis_aspect_and_resizes(self):
        for size in ((700, 456), (1400, 920), (500, 500), (700, 460)):
            self.assertEqual(to_field(Image.new("RGB", size, (200, 100, 50))).shape, (460, 700, 3))

    def test_each_photo_is_predicted_independently_of_its_batch_for_both_architectures(self):
        for name, conch in (("l4", None), ("u2", FakeConch()), ("f0", FakeConch())):
            model = build_model(tiny(name), FakeUni(), conch).eval()
            work = clean_work(fields(3))
            with torch.no_grad():
                full, alone = model(work), model(work[1:2])
            self.assertEqual((tuple(full[0].shape), tuple(full[1].shape)), ((3, 2), (3, 4)))
            torch.testing.assert_close(full[0][1:2], alone[0], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(full[1][1:2], alone[1], atol=1e-4, rtol=1e-4)

    def test_only_adapted_blocks_norm_and_heads_receive_gradients(self):
        model = build_model(tiny("l4", blocks=1), FakeUni(), FakeConch())
        names = set(model.trainable())
        self.assertTrue(all(".up." in n or ".down." in n or n.startswith(("head.", "uni.vit.norm.")) for n in names))
        self.assertTrue(any("blocks.2.attn.qkv.up" in n for n in names) and not any("blocks.1." in n for n in names))
        self.assertFalse(any(n.startswith("conch.") for n in names))
        gate, subtype = model(clean_work(fields(2)))
        (gate.sum() + subtype.sum()).backward()
        self.assertIsNotNone(model.uni.vit.blocks[2].attn.qkv.down.weight.grad)
        self.assertIsNone(model.uni.vit.blocks[1].attn.qkv.weight.grad)

    def test_dual_loss_ignores_subtype_logits_of_benign_photos(self):
        gate, subtype = torch.randn(4, 2), torch.randn(4, 4, requires_grad=True)
        target, ones = torch.tensor([0, 1, 0, 4]), torch.ones(4)
        dual_loss(gate, subtype, target, ones, ones, .1).backward()
        self.assertTrue((subtype.grad[[0, 2]] == 0).all() and (subtype.grad[[1, 3]] != 0).any())

    def test_decide_maps_gate_and_subtype_to_five_labels(self):
        pm, ps = np.array([.2, .5, .9]), np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.assertEqual(decide(pm, ps).tolist(), [0, 3, 4])

    def test_label_map_pools_benign_subtypes_and_orders_malignant_ones(self):
        from scripts.run_breakhis_image_hybrid import LABELS
        self.assertEqual(LABELS, {"A": 0, "F": 0, "PT": 0, "TA": 0, "DC": 1, "LC": 2, "MC": 3, "PC": 4})

    def test_sample_weights_average_one(self):
        w = sample_weights(np.array([0, 0, 1, 1, 1]), np.array(["a", "a", "b", "c", "c"]))
        self.assertAlmostEqual(w.mean(), 1.)

    def test_lang_split_uses_patient_halves_and_keeps_patients_apart(self):
        held_kinds = ["DC"] * 10 + ["LC"] * 2 + ["MC"] * 2 + ["PC"] * 2 + ["A", "F", "PT", "TA", "A", "F", "TA"]
        fit_kinds = ["DC"] * 27 + ["LC"] * 3 + ["MC"] * 7 + ["PC"] * 4 + ["A", "F", "PT", "TA"] * 4 + ["F"]
        kinds = held_kinds + fit_kinds
        ids = np.repeat([f"p{i}" for i in range(len(kinds))], 3)
        subtypes = np.repeat(kinds, 3)
        outer = np.flatnonzero(np.isin(ids, [f"p{i}" for i in range(len(held_kinds))]))
        fit, val, test = lang_split(ids, subtypes, outer[::-1], 0)
        self.assertEqual([len(set(ids[s])) for s in (fit, val, test)], [58, 11, 12])
        primary = {i: s for i, s in zip(ids, subtypes)}
        val_kinds = [primary[i] for i in set(ids[val])]
        self.assertEqual([val_kinds.count(k) for k in ("DC", "LC", "MC", "PC")], [5, 1, 1, 1])
        self.assertEqual(np.sort(np.concatenate([val, test])).tolist(), np.sort(outer).tolist())


class R1BundleTests(unittest.TestCase):
    def test_bundle_matches_the_trained_model_and_exposes_differentiable_cam_layers(self):
        torch.manual_seed(0)
        recipe = tiny("l4", blocks=1)
        for conch in (None, FakeConch()):
            uni = FakeUni()
            trained = build_model(recipe, copy.deepcopy(uni), copy.deepcopy(conch)).eval()
            with torch.no_grad():
                for p in trained.trainable().values():
                    p.add_(.01 * torch.randn_like(p))
            with tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                torch.save({k: v.detach() for k, v in trained.trainable().items()}, folder / "trainable.pt")
                (folder / "bundle.json").write_text(json.dumps({
                    "format": "breakhis-app-bundle-v1", "id": "uni2h" if conch is None else "uni2h-conch",
                    "python": "magset.r1_bundle:Bundle", "threshold": .5,
                    "encoders": {"uni2h": "x", "conch": None if conch is None else "y"},
                    "r1": {"recipe": recipe, "state": "trainable.pt"}, "card": {}}))
                bundle = Bundle.from_modules(folder, copy.deepcopy(uni), copy.deepcopy(conch))
                inputs = bundle.preprocess(Image.new("RGB", (700, 456), (180, 120, 160)))
                captured = {}
                for name, (module, _) in bundle.cam_layers().items():
                    module.register_forward_hook(lambda m, i, o, n=name: captured.__setitem__(n, o))
                gate, subtype = bundle.forward(inputs)
                self.assertEqual((tuple(gate.shape), tuple(subtype.shape)), ((1, 2), (1, 4)))
                with torch.no_grad():
                    reference = trained(inputs["work"])
                torch.testing.assert_close(gate.detach(), reference[0], atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(subtype.detach(), reference[1], atol=1e-4, rtol=1e-4)
                self.assertEqual(set(captured), {"uni2h"} if conch is None else {"uni2h", "conch"})
                grads = torch.autograd.grad(gate[0, 1], [captured[n] for n in captured])
                for name, grad in zip(captured, grads):
                    h, w = bundle.cam_layers()[name][1]
                    self.assertEqual(tuple(grad.shape[:2]), (1, h * w))
                    self.assertGreater(grad.abs().sum().item(), 0)


class R1LogitAdjustmentTests(unittest.TestCase):
    def test_subtype_offset_is_tau_times_log_weighted_prior(self):
        from magset.r1_adapt import subtype_offset
        offset = subtype_offset(np.array([1, 1, 2, 3, 4]), np.array([1., 1., 2., 2., 2.]), .5)
        np.testing.assert_allclose(offset, .5 * np.log([.25, .25, .25, .25]))
        offset = subtype_offset(np.array([1, 2, 3, 4]), np.array([4., 2., 1., 1.]), 1.)
        np.testing.assert_allclose(np.exp(offset), [.5, .25, .125, .125])

    def test_offset_changes_only_the_training_subtype_loss(self):
        gate, subtype = torch.randn(3, 2), torch.randn(3, 4)
        target, ones = torch.tensor([0, 2, 3]), torch.ones(3)
        plain = dual_loss(gate, subtype, target, ones, ones, 0.)
        shifted = dual_loss(gate, subtype, target, ones, ones, 0., torch.zeros(4))
        torch.testing.assert_close(plain, shifted)
        self.assertNotAlmostEqual(plain.item(), dual_loss(gate, subtype, target, ones, ones, 0., torch.tensor([0., 3., 0., 0.])).item())
