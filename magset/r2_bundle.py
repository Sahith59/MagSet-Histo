"""R2 app bundle: one photo -> frozen UNI2-h (and optionally CONCH) readouts -> R2 dual-step heads.

Implements the "Model bundle" contract of app/CONTRACT.md. Everything after the pixels is torch, so Grad-CAM works.
"""
import json
from pathlib import Path
import threading

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T

from magset.native_fields import CONCH_SHA256, UNI_SHA256, digest
from magset.r2_heads import R2Head
from magset.r2_tiles import (CONCH_GRID, CONCH_TILE, FIELD_POOL, IMAGENET, PATCH, UNI_GRID, UNI_LAYERS, UNI_PREFIX,
                             UNI_TILE, field_box, tile_boxes)

PHOTO = (700, 460)
WIDE = (224, 341)
LANG_UNI, LANG_CONCH = (256, 224), (512, 448)


def lang_view(image, side, crop):
    """Lang et al.'s test-time view: squash the whole photo to side x side (PIL bilinear), keep the centered crop.
    Identical to the clean version of scripts/cache_attention_tokens.py lang_views."""
    view = image.resize((side, side), Image_BILINEAR())
    edge = (side - crop) // 2
    return view.crop((edge, edge, edge + crop, edge + crop))


_ENCODERS = {}
_LOCK = threading.Lock()
# Encoders are shared between bundles and _uni hooks their blocks per call, so hooked forwards are serialized.
_FORWARD = threading.RLock()


def _verified(weights, expected):
    """The original checkpoint must match its SHA-256. A compact .safetensors copy (as the app backend accepts)
    must sit next to a provenance.json naming that original; the backend has already hashed the copy itself."""
    weights = Path(weights)
    if weights.suffix == ".safetensors":
        provenance = json.loads((weights.parent / "provenance.json").read_text())
        if provenance.get("source_sha256") != expected:
            raise ValueError(f"{weights} was not made from the expected checkpoint")
    elif digest(weights) != expected:
        raise ValueError(f"Unexpected weights at {weights}")
    return weights


def _state_dict(weights):
    if weights.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(weights), device="cpu")
    else:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    return {k.removeprefix("module."): v for k, v in state.items()}


def _shared(kind, weights, device, build):
    key = (kind, str(Path(weights).resolve()), device)
    with _LOCK:
        if key not in _ENCODERS:
            _ENCODERS[key] = build()
        return _ENCODERS[key]


def load_uni(weights, device):
    def build():
        import timm
        uni = timm.create_model(
            "vit_giant_patch14_224", pretrained=False, img_size=224, patch_size=14, depth=24, num_heads=24,
            init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
            mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True,
            global_pool="token")
        uni.load_state_dict(_state_dict(_verified(weights, UNI_SHA256)), strict=True)
        return uni.eval().to(device=device, dtype=torch.float32).requires_grad_(False)
    return _shared("uni", weights, device, build)


def load_conch(weights, device):
    def build():
        from conch.open_clip_custom import create_model_from_pretrained
        conch, transform = create_model_from_pretrained("conch_ViT-B-16", str(_verified(weights, CONCH_SHA256)),
                                                        device="cpu")
        return conch.eval().to(device=device, dtype=torch.float32).requires_grad_(False), transform
    return _shared("conch", weights, device, build)


class GradTap(nn.Module):
    """Identity on patch tokens. With autograd on, the frozen encoder's tokens become a leaf that requires grad,
    so hooks on this module see activations and their gradients (Grad-CAM)."""

    def forward(self, x):
        if torch.is_grad_enabled() and not x.requires_grad:
            x = x.detach().requires_grad_()
        return x


def pick(x, readout):
    if readout is None:
        return x
    if isinstance(readout, list):
        return x[..., readout, :].flatten(-2)
    return x[..., readout, :]


class Bundle:
    """Views: field (224x336 resize of the whole photo), native (700x448 crop at full resolution),
    tiles (six 224 native tiles), conch (CONCH 448 center view), lang (Lang's 256 squash and 224 center crop;
    CONCH: 512 squash and 448 crop). Only the views the heads need are computed."""

    def __init__(self, folder, uni_weights, conch_weights=None, device="cpu"):
        folder = Path(folder)
        self.meta = json.loads((folder / "bundle.json").read_text())
        self.device = device
        spec = torch.load(folder / "heads.pt", map_location="cpu", weights_only=True)
        self.members = []
        for member in spec["members"]:
            opts = member["options"]
            for state in member["states"]:
                head = R2Head(member["widths"], opts.get("technique", "globalctx"), opts.get("channels", 256),
                              opts.get("dropout", .4), opts.get("linear", False))
                head.load_state_dict(state)
                self.members.append((member["inputs"], head.eval().to(device)))
        self.keys = {key for inputs, _ in self.members for _, key, _, _ in inputs}
        prior = spec.get("prior")
        self.prior = None
        if prior is not None:
            self.prior = {"weight": float(prior["weight"]), "scale": float(prior["scale"]),
                          "protos": prior["protos"].to(device=device, dtype=torch.float32)}
            self.keys.add("field/conch_text")
        self.uni = load_uni(uni_weights, device)
        self.field_tap, self.native_tap, self.tile_tap, self.lang_tap = GradTap(), GradTap(), GradTap(), GradTap()
        self.needs_conch = any(k.startswith(("field/conch", "lang/conch")) or k == "native/tile_conch" for k in self.keys)
        self.conch = None
        if self.needs_conch:
            if conch_weights is None:
                raise ValueError("This bundle needs CONCH weights")
            self.conch, transform = load_conch(conch_weights, device)
            self.conch_view = T.Compose(transform.transforms[:2])
            self.conch_norm = T.Compose(transform.transforms[-2:])
        self.uni_norm = T.Compose([T.ToTensor(), T.Normalize(*IMAGENET)])
        self.wide = T.Compose([T.Resize(WIDE, interpolation=T.InterpolationMode.BILINEAR, antialias=True),
                               T.CenterCrop((224, 336))])

    def _photo(self, image):
        image = image.convert("RGB")
        if image.size not in (PHOTO, (700, 456)):
            image = image.resize(PHOTO, Image_BILINEAR())
        return image

    def preprocess(self, image):
        rgb = image.convert("RGB")
        out = {}
        if any(k.startswith("lang/uni") for k in self.keys):
            out["lang"] = self.uni_norm(lang_view(rgb, *LANG_UNI))[None]
        if any(k.startswith("lang/conch") for k in self.keys):
            out["lang_conch"] = self.conch_norm(lang_view(rgb, *LANG_CONCH))[None]
        image = self._photo(rgb)
        w, h = image.size
        if any(k.startswith("field/uni") for k in self.keys):
            out["field"] = self.uni_norm(self.wide(image))[None]
        if any(k.startswith("native/field") for k in self.keys):
            out["native"] = self.uni_norm(image.crop(field_box(w, h)))[None]
        if "native/tile_uni" in self.keys:
            out["tiles"] = torch.stack([self.uni_norm(image.crop(b)) for b in tile_boxes(w, h, UNI_TILE, UNI_GRID)])[None]
        if any(k.startswith("field/conch") for k in self.keys):
            out["conch"] = self.conch_norm(self.conch_view(image))[None]
        if "native/tile_conch" in self.keys:
            out["conch_tiles"] = torch.stack(
                [self.conch_norm(image.crop(b)) for b in tile_boxes(w, h, CONCH_TILE, CONCH_GRID)])[None]
        return {k: v.to(self.device) for k, v in out.items()}

    def _uni(self, pixels, tap=None, mosaic=None):
        """Readouts as in r2_tiles.uni_readouts. tap is applied to the patch tokens entering the last block,
        so its output lies on every path to the heads (Grad-CAM target). mosaic=(rows, cols) regroups tiles."""
        captured = {}
        with _FORWARD:
            hooks = [self.uni.blocks[i].register_forward_hook(lambda m, a, o, i=i: captured.__setitem__(i, o))
                     for i in UNI_LAYERS]
            if tap is not None:
                hooks.append(self.uni.blocks[-2].register_forward_hook(lambda m, a, o: self._tapped(o, tap, mosaic)))
            try:
                final = self.uni.forward_features(pixels)
            finally:
                for hook in hooks:
                    hook.remove()
        patches = final[:, UNI_PREFIX:]
        vectors = []
        for i in UNI_LAYERS:
            vectors += [captured[i][:, 0], captured[i][:, UNI_PREFIX:].mean(1)]
        vectors += [final[:, 0], patches.mean(1), final[:, 1:UNI_PREFIX].mean(1)]
        h, w = pixels.shape[2] // PATCH, pixels.shape[3] // PATCH
        return torch.stack(vectors, 1), patches.transpose(1, 2).reshape(len(pixels), -1, h, w)

    @staticmethod
    def _tapped(tokens, tap, mosaic):
        prefix, patches = tokens[:, :UNI_PREFIX], tokens[:, UNI_PREFIX:]
        if mosaic is None:
            return torch.cat([prefix, tap(patches)], 1)
        rows, cols = mosaic
        n, side, c = patches.shape[0], int(patches.shape[1] ** .5), patches.shape[2]
        b = n // (rows * cols)
        grid = patches.reshape(b, rows, cols, side, side, c).permute(0, 1, 3, 2, 4, 5)
        grid = tap(grid.reshape(b, rows * side * cols * side, c))
        grid = grid.reshape(b, rows, side, cols, side, c).permute(0, 1, 3, 2, 4, 5).reshape(n, side * side, c)
        return torch.cat([prefix, grid], 1)

    def features(self, inputs):
        store = {}
        if "field" in inputs:
            readouts, grid = self._uni(inputs["field"], self.field_tap)
            store["field/uni_vec"] = readouts[:, 6]
            store["field/uni_tok"] = F.avg_pool2d(grid, 2).permute(0, 2, 3, 1)
        if "native" in inputs:
            readouts, grid = self._uni(inputs["native"], self.native_tap)
            store["native/field_uni"] = readouts
            store["native/field_grid"] = F.adaptive_avg_pool2d(grid, FIELD_POOL).permute(0, 2, 3, 1)
        if "tiles" in inputs:
            b = len(inputs["tiles"])
            readouts, _ = self._uni(inputs["tiles"].flatten(0, 1), self.tile_tap, (UNI_GRID[1], UNI_GRID[0]))
            store["native/tile_uni"] = readouts.reshape(b, -1, *readouts.shape[1:])
        if "lang" in inputs:
            readouts, grid = self._uni(inputs["lang"], self.lang_tap)
            store["lang/uni_vec"] = readouts[:, 6]
            store["lang/uni_tok"] = F.avg_pool2d(grid, 2).permute(0, 2, 3, 1)
        for view, prefix in (("conch", "field"), ("lang_conch", "lang")):
            if view in inputs:
                c = inputs[view]
                store[f"{prefix}/conch_vec"] = self.conch.encode_image(c, normalize=False, proj_contrast=False)
                store[f"{prefix}/conch_text"] = self.conch.encode_image(c, normalize=True, proj_contrast=True)
                tokens = self.conch.visual.trunk(c)[:, 1:]
                grid = tokens.transpose(1, 2).reshape(len(c), -1, 28, 28)
                store[f"{prefix}/conch_tok"] = F.avg_pool2d(grid, 4).permute(0, 2, 3, 1)
        if "conch_tiles" in inputs:
            b, t = inputs["conch_tiles"].shape[:2]
            x = inputs["conch_tiles"].flatten(0, 1)
            vec = self.conch.encode_image(x, normalize=False, proj_contrast=False)
            text = self.conch.encode_image(x, normalize=True, proj_contrast=True)
            store["native/tile_conch"] = torch.stack([vec, text], 1).reshape(b, t, 2, -1)
        return store

    def forward(self, inputs):
        store = self.features(inputs)
        pm, ps = [], []
        for spec, head in self.members:
            gate, sub = head({name: pick(store[key], r).float() for name, key, r, _ in spec})
            pm.append(gate.softmax(1))
            ps.append(sub.softmax(1))
        gate = torch.stack(pm).mean(0).clamp_min(1e-12).log()
        sub = torch.stack(ps).mean(0).clamp_min(1e-12).log()
        if self.prior is not None:
            sims = store["field/conch_text"] @ self.prior["protos"][4:].T
            sub = sub + self.prior["weight"] * torch.log_softmax(self.prior["scale"] * sims, 1)
        return gate, sub

    def cam_layers(self):
        """Each tap outputs UNI2-h patch tokens (B, h*w, 1536), row-major, prefix tokens removed,
        as they enter the last transformer block. A deletion test on 40 BreakHis photos found Grad-CAM here more
        faithful than at the last block's norm1 (the usual ViT choice), because both the CLS readout and the
        patch-grid branch of the heads depend on these tokens.

        When CONCH reads only Lang's 448 view, which covers the same central region as the UNI2-h view, its tokens
        entering the last block (28 x 28 after the CLS token) are added too and the two maps are averaged; in the
        same deletion test this was more faithful than UNI2-h alone. CONCH's trunk runs several times per forward on
        that one input, and the CAM code sums the gradients of every run."""
        views = self.preprocess_views()
        out = {}
        if "native" in views:
            out["uni2h_native"] = (self.native_tap, (32, 50))
        if "field" in views:
            out["uni2h_field"] = (self.field_tap, (16, 24))
        if "tiles" in views:
            out["uni2h_tiles"] = (self.tile_tap, (2 * 16, 3 * 16))
        if "lang" in views:
            out["uni2h_lang"] = (self.lang_tap, (16, 16))
            if self._conch_reads_only_lang():
                out["conch_lang"] = (self.conch.visual.trunk.blocks[-2], (28, 28))
        return out

    def _conch_reads_only_lang(self):
        conch_keys = {k for k in self.keys if "conch" in k}
        return self.conch is not None and bool(conch_keys) and all(k.startswith("lang/conch") for k in conch_keys)

    def cam_box(self, width, height):
        """Photo region under the token grid of the first CAM layer (cam_layers order)."""
        views = self.preprocess_views()
        if "native" in views:
            if (width, height) in (PHOTO, (700, 456)):
                return field_box(width, height)
            left, top, right, bottom = field_box(*PHOTO)
            return (left * width / PHOTO[0], top * height / PHOTO[1], right * width / PHOTO[0], bottom * height / PHOTO[1])
        if views == {"lang"}:
            # The squashed photo keeps its central crop/side fraction (224/256 = 87.5%) in each direction.
            side, crop = LANG_UNI
            edge = (side - crop) // 2
            return edge * width / side, edge * height / side, (edge + crop) * width / side, (edge + crop) * height / side
        # The field view keeps 336 of 341 resized columns (2 dropped on the left, 3 on the right): under 1% of the
        # width and a fifth of one token, so its grid is mapped onto the whole photo.
        return 0, 0, width, height

    def preprocess_views(self):
        views = set()
        if any(k.startswith("field/uni") for k in self.keys):
            views.add("field")
        if any(k.startswith("native/field") for k in self.keys):
            views.add("native")
        if "native/tile_uni" in self.keys:
            views.add("tiles")
        if any(k.startswith("lang/uni") for k in self.keys):
            views.add("lang")
        return views


def Image_BILINEAR():
    from PIL import Image
    return Image.Resampling.BILINEAR
