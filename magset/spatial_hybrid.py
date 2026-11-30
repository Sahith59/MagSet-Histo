"""Stage-specific fusion of full-field and local image descriptors for BreakHis."""
import math

import numpy as np
import torch
import torch.nn.functional as F


def _check_arrays(arrays, mode, widths=None):
    if mode not in ("single", "spatial") or not arrays:
        raise ValueError("Expected single or spatial mode and at least one image encoder")
    views = 1 if mode == "single" else 5
    matrices = [np.asarray(array) for array in arrays]
    for matrix in matrices:
        if matrix.ndim != 3 or matrix.shape[1] != views or matrix.shape[2] < 1:
            raise ValueError(f"Each encoder must supply an (images, {views}, features) array")
        if matrix.shape[0] != matrices[0].shape[0] or matrix.dtype.kind != "f":
            raise ValueError("Image features must be floating-point and aligned across encoders")
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite image descriptor")
    if widths is not None and [m.shape[2] for m in matrices] != widths:
        raise ValueError("Image encoder widths differ from the fitted model")
    return matrices


def _to_tensor(array, device):
    return torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float64, device=device)


def _fit_normalizer(values, axes, prefix):
    scale, mean = torch.std_mean(values, dim=axes, unbiased=False)
    return {prefix + "_mean": mean.cpu().numpy(),
            prefix + "_scale": scale.clamp_min(1e-6).cpu().numpy()}


def _normalize(values, stats, prefix, device):
    centered = (values - _to_tensor(stats[prefix + "_mean"], device)) / _to_tensor(
        stats[prefix + "_scale"], device)
    return F.normalize(centered, p=2, dim=-1, eps=1e-12)


def _features(arrays, rows, mode, device, normalizers=None):
    fitting = normalizers is None
    normalizers = [] if fitting else normalizers
    globals_, locals_ = [], []
    for ix, array in enumerate(arrays):
        values = _to_tensor(array[rows], device)
        global_values = values[:, 0]
        if fitting:
            stats = _fit_normalizer(global_values, (0,), "global")
            if mode == "spatial":
                stats.update(_fit_normalizer(values[:, 1:], (0, 1), "local"))
            normalizers.append(stats)
        stats = normalizers[ix]
        globals_.append(_normalize(global_values, stats, "global", device))
        if mode == "spatial":
            locals_.append(_normalize(values[:, 1:], stats, "local", device))
    branch_scale = 1 / math.sqrt(len(arrays))
    global_features = torch.cat(globals_, dim=-1) * branch_scale
    local_features = torch.cat(locals_, dim=-1) * branch_scale if locals_ else None
    return global_features, local_features, normalizers


def _logits(global_features, local_features, global_weight, local_weight, bias):
    scores = F.linear(global_features, global_weight)
    if local_features is not None:
        local_scores = F.linear(local_features, local_weight)
        pooled = torch.logsumexp(local_scores, dim=1) - math.log(local_scores.shape[1])
        scores = 0.5 * (scores + pooled)
    return scores + bias


def _weights(target, groups):
    class_counts = np.bincount(target)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1 / np.sqrt(class_counts[target] * counts[inverse])
    return weights / weights.mean()


def _fit_stage(arrays, rows, labels, groups, mode, device):
    global_features, local_features, normalizers = _features(arrays, rows, mode, device)
    weights = _to_tensor(_weights(labels, groups), device)
    target = torch.as_tensor(labels, dtype=torch.long, device=device)
    classes = int(labels.max()) + 1
    shape = (classes, global_features.shape[-1])
    global_weight = global_features.new_zeros(shape, requires_grad=True)
    bias = global_features.new_zeros(classes, requires_grad=True)
    parameters = [global_weight, bias]
    local_weight = None
    if mode == "spatial":
        local_weight = global_features.new_zeros(shape, requires_grad=True)
        parameters.append(local_weight)
    optimizer = torch.optim.LBFGS(parameters, max_iter=120, max_eval=240, history_size=20,
                                  tolerance_grad=1e-7, tolerance_change=1e-12,
                                  line_search_fn="strong_wolfe")
    loss_history = []

    def objective():
        scores = _logits(global_features, local_features, global_weight, local_weight, bias)
        loss = (weights * F.cross_entropy(scores, target, reduction="none")).mean()
        penalty = global_weight.square().sum()
        if local_weight is not None:
            penalty = penalty + local_weight.square().sum()
        return loss + penalty / (2 * 10.0 * len(target))

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        value = float(loss.detach())
        if not math.isfinite(value):
            raise FloatingPointError("LBFGS produced a nonfinite spatial objective")
        loss.backward()
        loss_history.append(value)
        return loss

    optimizer.step(closure)
    evaluations = len(loss_history)
    final = float(closure().detach())  # Recompute value and gradient at accepted parameters.
    max_gradient = max(float(p.grad.abs().max()) for p in parameters)
    iterations = int(optimizer.state[global_weight]["n_iter"])
    if not math.isfinite(max_gradient) or final > loss_history[0] + 1e-10:
        raise FloatingPointError("Spatial optimization failed the final objective/gradient check")
    model = {"normalizers": normalizers, "global_weight": global_weight.detach().cpu().numpy(),
             "bias": bias.detach().cpu().numpy()}
    if local_weight is not None:
        model["local_weight"] = local_weight.detach().cpu().numpy()
    model["fit"] = {"images": len(target), "classes": classes,
                    "class_support": np.bincount(labels, minlength=classes).tolist(),
                    "parameters": sum(p.numel() for p in parameters), "iterations": iterations,
                    "function_evaluations": evaluations, "initial_loss": loss_history[0],
                    "final_loss": final, "final_max_abs_gradient": max_gradient,
                    "reached_iteration_limit": iterations >= 120, "gradient_below_1e_5": max_gradient <= 1e-5,
                    "line_search_evaluations_and_final_loss": loss_history}
    return model


def fit_spatial(arrays, labels, groups, mode="spatial", device="cuda"):
    """Fit a binary router and a conditional four-class expert on canonical training fields."""
    matrices = _check_arrays(arrays, mode)
    labels, groups = np.asarray(labels), np.asarray(groups)
    if labels.dtype.kind not in "iu" or labels.shape != (len(matrices[0]),) or groups.shape != labels.shape:
        raise ValueError("Expected one integer label and one group per training field")
    if not np.array_equal(np.unique(labels), np.arange(5)):
        raise ValueError("Fitting requires all five BreakHis categories")
    labels = labels.astype(np.int64, copy=False)
    malignant = labels > 0
    return {"format_version": 1, "mode": mode, "widths": [m.shape[2] for m in matrices],
            "gate": _fit_stage(matrices, slice(None), malignant.astype(np.int64), groups, mode, device),
            "subtype": _fit_stage(matrices, malignant, labels[malignant] - 1, groups[malignant], mode, device)}


@torch.inference_mode()
def predict_spatial(model, arrays, device="cuda"):
    """Return P(malignant) and P(DC, LC, MC, PC | malignant) for each input field."""
    if model["format_version"] != 1:
        raise ValueError("Unsupported spatial model format")
    mode = model["mode"]
    matrices = _check_arrays(arrays, mode, model["widths"])
    probabilities = []
    for name in ("gate", "subtype"):
        stage = model[name]
        global_features, local_features, _ = _features(
            matrices, slice(None), mode, device, stage["normalizers"])
        local_weight = _to_tensor(stage["local_weight"], device) if mode == "spatial" else None
        scores = _logits(global_features, local_features, _to_tensor(stage["global_weight"], device),
                         local_weight, _to_tensor(stage["bias"], device))
        probabilities.append(torch.softmax(scores, dim=1).cpu().numpy())
    return probabilities[0][:, 1], probabilities[1]
