"""End-to-end adaptation of UNI2-h (optionally fused with frozen CONCH) on one photo, with dual-step heads.

One photo in, one answer out: every operation acts on a single photo, so a prediction never depends on the
rest of the batch. Pixels arrive as the whole 700x460 field (uint8, HWC), are resized to 448x682 (training
applies stain, colour and geometric augmentation instead), then cut into a 224x336 UNI2-h view and a 448x448
CONCH view.
"""
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from magset.attention_heads import DualStep

FIELD = (460, 700)
WORK = (448, 682)
UNI_RESIZE, UNI_CROP = (224, 341), (224, 336)
CONCH_SIDE = 448
UNI_GRID, CONCH_GRID = (16, 24), (28, 28)
UNI_PREFIX = 9
IMAGENET = ((.485, .456, .406), (.229, .224, .225))
OPENAI = ((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))
HED_FROM_RGB = np.linalg.inv(np.array([[.65, .70, .29], [.07, .99, .11], [.27, .57, .78]]))
TTA_FLIPS = ((), (-1,), (-2,), (-2, -1))

BASE = dict(epochs=8, eval_epochs=(2, 4, 6, 8), batch=32, lr_head=3e-4, lr_enc=2e-4, wd=.05, warmup=1.,
            smoothing=.1, ema=.995, rank=8, alpha=16, targets=("attn", "mlp"), llrd=1., zoom=(.65, 1.),
            rotate=15., stain=(.15, .03), color=.1, technique="globalctx", la_tau=0.)
SHORT = dict(epochs=4, eval_epochs=(1, 2, 3, 4), warmup=.5)
RECIPES = {
    "f0": dict(BASE, mode="frozen", blocks=0),
    "l4": dict(BASE, mode="lora", blocks=4),
    "l12": dict(BASE, mode="lora", blocks=12),
    "u2": dict(BASE, mode="unfreeze", blocks=2, lr_enc=1e-5, llrd=.8),
    "l12s": dict(BASE, mode="lora", blocks=12, **SHORT),
    "l24s": dict(BASE, mode="lora", blocks=24, **SHORT),
    "l12sb": dict(BASE, mode="lora", blocks=12, la_tau=1., **SHORT),
}


def to_field(image):
    """Any RGB photo -> uint8 (460, 700, 3): centre-crop to the BreakHis aspect, then resize."""
    image = image.convert("RGB")
    width, height = image.size
    target = FIELD[1] / FIELD[0]
    if abs(width / height - target) > 1e-3:
        if width / height > target:
            keep = round(height * target)
            box = ((width - keep) // 2, 0, (width - keep) // 2 + keep, height)
        else:
            keep = round(width / target)
            box = (0, (height - keep) // 2, width, (height - keep) // 2 + keep)
        image = image.crop(box)
    if image.size != (FIELD[1], FIELD[0]):
        image = image.resize((FIELD[1], FIELD[0]), Image.Resampling.BILINEAR)
    return np.array(image, dtype=np.uint8)


def as_float(fields):
    """uint8 (B, H, W, 3) -> float (B, 3, H, W) in [0, 1]."""
    return fields.permute(0, 3, 1, 2).float() / 255


def clean_work(fields):
    return F.interpolate(as_float(fields), size=WORK, mode="bilinear", antialias=True, align_corners=False)


def stain_jitter(x, scale, shift, generator):
    """Per-photo HED scaling and shift, as in scripts/cache_attention_tokens.py but on the GPU."""
    to_hed = torch.as_tensor(HED_FROM_RGB, dtype=x.dtype, device=x.device)
    density = -torch.log((x * 255 + 1) / 256)
    hed = torch.einsum("bchw,cd->bdhw", density, to_hed)
    shape = (len(x), 3, 1, 1)
    factor = 1 + scale * (2 * torch.rand(shape, generator=generator, device=x.device) - 1)
    offset = shift * (2 * torch.rand(shape, generator=generator, device=x.device) - 1)
    density = torch.einsum("bdhw,dc->bchw", hed * factor + offset, torch.linalg.inv(to_hed))
    return ((256 * torch.exp(-density) - 1) / 255).clamp(0, 1)


def colour_jitter(x, strength, generator):
    def draw():
        return 1 + strength * (2 * torch.rand((len(x), 1, 1, 1), generator=generator, device=x.device) - 1)
    x = x * draw()
    mean = x.mean((1, 2, 3), keepdim=True)
    x = mean + (x - mean) * draw()
    grey = x.mean(1, keepdim=True)
    return (grey + (x - grey) * draw()).clamp(0, 1)


def affine_thetas(n, zoom, rotate, generator, device):
    """Random zoom, translation, rotation and flips in normalised coordinates of a 460x700 field."""
    def uniform(low, high):
        return low + (high - low) * torch.rand(n, generator=generator, device=device)
    scale = uniform(*zoom)
    angle = torch.deg2rad(uniform(-rotate, rotate))
    flip_x = torch.where(torch.rand(n, generator=generator, device=device) < .5, -1., 1.)
    flip_y = torch.where(torch.rand(n, generator=generator, device=device) < .5, -1., 1.)
    shift_x, shift_y = uniform(-1, 1) * (1 - scale), uniform(-1, 1) * (1 - scale)
    aspect = FIELD[1] / FIELD[0]
    cos, sin = torch.cos(angle), torch.sin(angle)
    row0 = torch.stack([cos * scale * flip_x, -sin * scale * flip_y / aspect, shift_x], 1)
    row1 = torch.stack([sin * scale * flip_x * aspect, cos * scale * flip_y, shift_y], 1)
    return torch.stack([row0, row1], 1)


def augmented_work(fields, recipe, generator):
    x = as_float(fields)
    x = stain_jitter(x, *recipe["stain"], generator)
    x = colour_jitter(x, recipe["color"], generator)
    theta = affine_thetas(len(x), recipe["zoom"], recipe["rotate"], generator, x.device)
    grid = F.affine_grid(theta, (len(x), 3, *WORK), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def normalise(x, stats):
    mean, std = (torch.tensor(s, dtype=x.dtype, device=x.device)[:, None, None] for s in stats)
    return (x - mean) / std


def uni_view(work):
    x = F.interpolate(work, size=UNI_RESIZE, mode="bilinear", antialias=True, align_corners=False)
    left = (UNI_RESIZE[1] - UNI_CROP[1]) // 2
    return normalise(x[..., left:left + UNI_CROP[1]], IMAGENET)


def conch_view(work):
    left = (WORK[1] - CONCH_SIDE) // 2
    return normalise(work[..., left:left + CONCH_SIDE], OPENAI)


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** .5)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


LORA_TARGETS = {"attn": ("attn.qkv", "attn.proj"), "mlp": ("mlp.fc1", "mlp.fc2")}


def inject_lora(blocks, rank, alpha, targets):
    for block in blocks:
        for path in (p for t in targets for p in LORA_TARGETS[t]):
            owner_path, attribute = path.rsplit(".", 1)
            owner = block.get_submodule(owner_path)
            setattr(owner, attribute, LoRALinear(getattr(owner, attribute), rank, alpha))


class GradTap(nn.Module):
    """Identity on patch tokens. Grad-CAM hooks this module; when enabled it makes frozen tokens differentiable."""

    def __init__(self):
        super().__init__()
        self.enabled = False

    def forward(self, tokens):
        if self.enabled and torch.is_grad_enabled() and not tokens.requires_grad:
            tokens = tokens.detach().requires_grad_()
        return tokens


def build_uni(weights=None):
    import timm

    vit = timm.create_model(
        "vit_giant_patch14_224", pretrained=False, img_size=224, patch_size=14, depth=24, num_heads=24,
        init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
        mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
    if weights is not None:
        timm.models.load_checkpoint(vit, str(weights), strict=True)
    return vit


def build_conch(weights, device="cpu"):
    from conch.open_clip_custom import create_model_from_pretrained

    model, _ = create_model_from_pretrained("conch_ViT-B-16", str(weights), device=device)
    return model.visual


class UniEncoder(nn.Module):
    """UNI2-h with the last `blocks` blocks adapted (LoRA or unfrozen). Returns CLS and 2x2-pooled patch tokens."""

    def __init__(self, vit, recipe, frozen_dtype=torch.float32):
        super().__init__()
        self.vit = vit.requires_grad_(False).to(frozen_dtype)
        mode, blocks = recipe["mode"], recipe["blocks"]
        self.first_adapted = len(vit.blocks) - blocks
        adapted = vit.blocks[self.first_adapted:]
        if mode == "lora":
            inject_lora(adapted, recipe["rank"], recipe["alpha"], recipe["targets"])
        elif mode == "unfreeze":
            adapted.float().requires_grad_(True)
        elif mode != "frozen":
            raise ValueError(mode)
        if mode != "frozen":
            vit.norm.float().requires_grad_(True)
        self.tap = GradTap()

    def forward(self, image):
        vit, last = self.vit, len(self.vit.blocks) - 1
        x = vit.patch_embed(image)
        x = vit.norm_pre(vit.patch_drop(vit._pos_embed(x)))
        with torch.no_grad():
            for block in vit.blocks[:min(self.first_adapted, last)]:
                x = block(x)
        for index in range(min(self.first_adapted, last), last + 1):
            if index == last:
                x = torch.cat([x[:, :UNI_PREFIX], self.tap(x[:, UNI_PREFIX:])], 1)
            x = vit.blocks[index](x)
        x = vit.norm(x)
        h, w = image.shape[-2] // 14, image.shape[-1] // 14
        grid = x[:, UNI_PREFIX:].reshape(len(x), h, w, -1).permute(0, 3, 1, 2)
        return x[:, 0], F.avg_pool2d(grid, 2).permute(0, 2, 3, 1)


class ConchEncoder(nn.Module):
    """Frozen CONCH ViT-B/16: the 512-d pre-projection image vector and 4x4-pooled trunk tokens."""

    def __init__(self, visual, frozen_dtype=torch.float32):
        super().__init__()
        self.visual = visual.requires_grad_(False).to(frozen_dtype)
        self.tap = GradTap()

    def forward(self, image):
        visual = self.visual
        with torch.no_grad():
            tokens = visual.trunk(image)
        tokens = torch.cat([tokens[:, :1], self.tap(tokens[:, 1:])], 1)
        vector = visual.ln_contrast(visual.attn_pool_contrast(tokens)[:, 0])
        grid = tokens[:, 1:].reshape(len(tokens), *CONCH_GRID, -1).permute(0, 3, 1, 2)
        return vector, F.avg_pool2d(grid, 4).permute(0, 2, 3, 1)


class AdaptedDualStep(nn.Module):
    """Pixels (448x682 work view in [0, 1]) -> binary logits [B, 2] and subtype logits [B, 4] (DC LC MC PC)."""

    def __init__(self, uni, conch=None, technique="globalctx", amp=False):
        super().__init__()
        self.uni, self.conch, self.amp = uni, conch, amp
        self.head = DualStep("uni" if conch is None else "concat", technique)

    def features(self, work):
        device = "cuda" if work.is_cuda else "cpu"
        with torch.autocast(device, dtype=torch.bfloat16, enabled=self.amp):
            uni_vec, uni_tok = self.uni(uni_view(work))
            batch = {"uni_vec": uni_vec, "uni_tok": uni_tok}
            if self.conch is not None:
                batch["conch_vec"], batch["conch_tok"] = self.conch(conch_view(work))
        return {k: v.float() for k, v in batch.items()}

    def forward(self, work):
        gate, subtype, _ = self.head(self.features(work))
        return gate, subtype

    def trainable(self):
        return {k: p for k, p in self.named_parameters() if p.requires_grad}


def build_model(recipe, uni_vit, conch_visual=None, frozen_dtype=torch.float32, amp=False):
    uni = UniEncoder(uni_vit, recipe, frozen_dtype)
    conch = None if conch_visual is None else ConchEncoder(conch_visual, frozen_dtype)
    return AdaptedDualStep(uni, conch, recipe["technique"], amp)


def sample_weights(labels, groups):
    """Same tempered weights as scripts/run_attention_hybrid.py: 1 / sqrt(class photos x patient photos)."""
    _, index, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / np.sqrt(np.bincount(labels)[labels] * counts[index])
    return w / w.mean()


def dual_loss(gate, subtype, target, w_gate, w_sub, smoothing, subtype_offset=None):
    """subtype_offset (tau * log prior) is added to the subtype logits during training only (logit adjustment)."""
    if subtype_offset is not None:
        subtype = subtype + subtype_offset
    loss = .5 * (w_gate * F.cross_entropy(gate, (target > 0).long(), reduction="none", label_smoothing=smoothing)).mean()
    malignant = target > 0
    if malignant.any():
        per = F.cross_entropy(subtype[malignant], target[malignant] - 1, reduction="none", label_smoothing=smoothing)
        loss = loss + .5 * (w_sub[malignant] * per).sum() / malignant.sum()
    return loss


def subtype_offset(labels, weights, tau):
    """tau * log of the weighted subtype mass among malignant training photos (labels 1..4)."""
    mass = np.bincount(labels - 1, weights=weights, minlength=4)
    return tau * np.log(mass / mass.sum())


def decide(pm, ps, threshold=.5):
    return np.where(pm >= threshold, ps.argmax(1) + 1, 0)


def lang_split(ids, subtypes, outer, split, expected=(58, 11, 12)):
    """Training = every photo outside the ZIP's test_idx; held-out IDs cut by patient_halves() unchanged."""
    from scripts.run_lang_protocol import patient_halves

    outer = np.sort(outer)
    fit = np.setdiff1d(np.arange(len(ids)), outer)
    val, test = patient_halves(ids, subtypes, outer, split)
    sides = [set(ids[s]) for s in (fit, val, test)]
    if [len(s) for s in sides] != list(expected) or len(set.union(*sides)) != sum(expected):
        raise ValueError(f"Patient IDs overlap or counts differ: {[len(s) for s in sides]}")
    return fit, val, test
