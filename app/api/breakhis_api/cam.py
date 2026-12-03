"""Grad-CAM and Grad-CAM++ on ViT patch tokens, computed through Bundle.forward with autograd."""
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F

METHODS = ("gradcam", "gradcam++")
EPS = 1e-7


@contextmanager
def record_tokens(layers: dict):
    """Capture each layer's output as a fresh leaf that requires grad and feeds the rest of the forward.

    Gradients then flow from the logits back to the token layer only, which keeps backward cheap and
    works even when the encoder parameters are frozen. A module that runs several times in one forward on the
    same input (CONCH's trunk does) keeps every call, so explain_target can add up all of its gradient paths.
    """
    captured, handles = {}, []

    def hook_for(name):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            leaf = tensor.detach().requires_grad_(True)
            captured.setdefault(name, []).append(leaf)
            if isinstance(output, tuple):
                return (leaf, *output[1:])
            if isinstance(output, list):
                return [leaf, *output[1:]]
            return leaf
        return hook

    try:
        for name, (module, _) in layers.items():
            handles.append(module.register_forward_hook(hook_for(name)))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def token_grid(tensor: torch.Tensor, grid: tuple) -> torch.Tensor:
    """Return [h, w, C] patch tokens for batch item 0, dropping CLS/register tokens that precede the patches."""
    h, w = grid
    count = h * w
    if tensor.dim() == 3:
        if tensor.shape[0] == 1 and tensor.shape[1] >= count:
            return tensor[0, tensor.shape[1] - count:, :].reshape(h, w, -1)
        if tensor.shape[1] == 1 and tensor.shape[0] >= count:
            return tensor[tensor.shape[0] - count:, 0, :].reshape(h, w, -1)
    if tensor.dim() == 4 and tensor.shape[0] == 1:
        if tuple(tensor.shape[2:]) == (h, w):
            return tensor[0].permute(1, 2, 0)
        if tuple(tensor.shape[1:3]) == (h, w):
            return tensor[0]
    raise ValueError(f"Cannot read a {h}x{w} token grid from a tensor of shape {tuple(tensor.shape)}")


def gradcam(activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
    weights = gradients.mean(dim=(0, 1))
    return F.relu((activations * weights).sum(-1))


def gradcam_plus_plus(activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
    g2 = gradients.pow(2)
    g3 = g2 * gradients
    total = activations.sum(dim=(0, 1), keepdim=True)
    alpha = g2 / (2 * g2 + total * g3 + EPS)
    alpha = torch.where(gradients != 0, alpha, torch.zeros_like(alpha))
    weights = (alpha * F.relu(gradients)).sum(dim=(0, 1))
    return F.relu((activations * weights).sum(-1))


def scaled(values: np.ndarray) -> np.ndarray:
    """Min-max scale to 0..1, as pytorch-grad-cam's scale_cam_image does; a flat map carries no evidence and is 0."""
    values = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if not values.size:
        return values
    span = values.max() - values.min()
    return (values - values.min()) / span if span > 0 else np.zeros_like(values)


def normalized(cam: torch.Tensor) -> np.ndarray:
    return scaled(cam.detach().cpu().double().numpy())


def _layer_gradients(names, captured, grads):
    """Sum each layer's gradients over its calls; every call must have seen the same activations."""
    out, start = {}, 0
    for name in names:
        calls = captured[name]
        parts = [g for g in grads[start:start + len(calls)] if g is not None]
        start += len(calls)
        if not parts:
            continue
        first = calls[0].detach()
        if any(c.shape != first.shape or not torch.allclose(c.detach(), first, rtol=1e-3, atol=1e-4) for c in calls[1:]):
            raise ValueError(f"Layer {name} ran on different inputs within one forward; its Grad-CAM is undefined")
        out[name] = (first, torch.stack(parts).sum(0))
    return out


def explain_target(target: torch.Tensor, captured: dict, layers: dict, method: str) -> np.ndarray | None:
    """One 0..1 map on the first layer's grid; several layers are scaled, resampled and averaged."""
    names = [name for name in layers if captured.get(name)]
    if not names or not target.requires_grad:
        return None
    leaves = [leaf for name in names for leaf in captured[name]]
    grads = torch.autograd.grad(target, leaves, retain_graph=True, allow_unused=True)
    combine = gradcam if method == "gradcam" else gradcam_plus_plus
    base = layers[names[0]][1]
    maps = []
    for name, (acts, grad) in _layer_gradients(names, captured, grads).items():
        grid = layers[name][1]
        cam = normalized(combine(token_grid(acts, grid).float(), token_grid(grad, grid).float()))
        if cam.shape != tuple(base):
            tensor = torch.as_tensor(cam, dtype=torch.float32)[None, None]
            cam = F.interpolate(tensor, size=tuple(base), mode="bilinear", align_corners=False)[0, 0].double().numpy()
        maps.append(cam)
    if not maps:
        return None
    return np.clip(scaled(np.mean(maps, axis=0)), 0.0, 1.0)
