"""Frozen UNI2-h and CONCH readers with the exact preprocessing of magset/native_fields.py.

One instance per (encoder, weights file, device) is shared by every bundle in the process.
"""
from pathlib import Path
import threading

import torch
from torchvision import transforms as T

UNI_GRID = (16, 16)
CONCH_GRID = (28, 28)
_cache: dict = {}
_lock = threading.Lock()


def read_state_dict(path: Path) -> dict:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state) if isinstance(state, dict) else state
    return {key.removeprefix("module."): value for key, value in state.items()}


def _freeze(model, device):
    model = model.eval().to(device=device, dtype=torch.float32)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def build_uni(weights: Path, device: str):
    import timm

    model = timm.create_model(
        "vit_giant_patch14_224", pretrained=False, img_size=224, patch_size=14, depth=24, num_heads=24,
        init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
        mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True,
        global_pool="token")
    # assign=True adopts the checkpoint tensors and frees the random initialization right away
    model.load_state_dict(read_state_dict(weights), strict=True, assign=True)
    return _freeze(model, device)


def uni_transform():
    return T.Compose([
        T.Resize(224, interpolation=T.InterpolationMode.BILINEAR, antialias=True),
        T.CenterCrop(224), T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])


def build_conch(weights: Path, device: str):
    from conch.open_clip_custom import create_model_from_pretrained

    model, transform = create_model_from_pretrained("conch_ViT-B-16", str(weights), device="cpu")
    return _freeze(model, device), transform


def shared(kind: str, weights: Path, device: str):
    key = (kind, str(Path(weights).resolve()), device)
    with _lock:
        if key not in _cache:
            _cache[key] = build_uni(weights, device) if kind == "uni" else build_conch(weights, device)
        return _cache[key]
