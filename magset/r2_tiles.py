"""Native-resolution tiling geometry and frozen-encoder readouts for one BreakHis photo (R2)."""
import numpy as np
import torch

UNI_TILE, UNI_GRID = 224, (3, 2)
CONCH_TILE, CONCH_GRID = 448, (2, 1)
PATCH = 14
UNI_LAYERS = (11, 15, 19)
UNI_PREFIX = 9
FIELD_POOL = (8, 12)
READOUTS = ("cls12", "mean12", "cls16", "mean16", "cls20", "mean20", "cls", "mean", "reg")
IMAGENET = ((.485, .456, .406), (.229, .224, .225))


def positions(length, size, count):
    if size > length:
        raise ValueError(f"Tile {size} exceeds side {length}")
    if count == 1:
        return [(length - size) // 2]
    return [int(round(p)) for p in np.linspace(0, length - size, count)]


def tile_boxes(width, height, size, grid):
    """Row-major (left, top, right, bottom) boxes evenly spread over the whole field."""
    nx, ny = grid
    return [(x, y, x + size, y + size) for y in positions(height, size, ny) for x in positions(width, size, nx)]


def field_box(width, height, patch=PATCH):
    """Largest centered crop whose sides are multiples of the patch size."""
    w, h = width // patch * patch, height // patch * patch
    left, top = (width - w) // 2, (height - h) // 2
    return left, top, left + w, top + h


def uni_readouts(uni, pixels, pool=None):
    """Nine 1536-vectors per image: CLS and patch mean at blocks 12/16/20, final CLS, patch mean and register mean.

    pixels: (B, 3, H, W) normalized. Returns (B, 9, 1536) and, if pool is given, the final patch grid pooled to it.
    """
    captured = {}
    hooks = [uni.blocks[i].register_forward_hook(lambda m, a, out, i=i: captured.__setitem__(i, out)) for i in UNI_LAYERS]
    try:
        final = uni.forward_features(pixels)
    finally:
        for hook in hooks:
            hook.remove()
    vectors = []
    for i in UNI_LAYERS:
        x = captured[i]
        vectors += [x[:, 0], x[:, UNI_PREFIX:].mean(1)]
    patches = final[:, UNI_PREFIX:]
    vectors += [final[:, 0], patches.mean(1), final[:, 1:UNI_PREFIX].mean(1)]
    out = torch.stack([v.float() for v in vectors], 1)
    if pool is None:
        return out, None
    h, w = pixels.shape[2] // PATCH, pixels.shape[3] // PATCH
    grid = patches.float().transpose(1, 2).reshape(len(pixels), -1, h, w)
    grid = torch.nn.functional.adaptive_avg_pool2d(grid, pool).permute(0, 2, 3, 1)
    return out, grid


def conch_readouts(conch, pixels):
    """CONCH pre-projection embedding and normalized contrastive embedding: (B, 2, 512)."""
    vec = conch.encode_image(pixels, normalize=False, proj_contrast=False)
    text = conch.encode_image(pixels, normalize=True, proj_contrast=True)
    return torch.stack([vec.float(), text.float()], 1)
