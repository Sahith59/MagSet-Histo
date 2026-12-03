"""Two-step decision and Grad-CAM explanations for one decoded photo."""
from datetime import datetime, timezone
import time
import uuid

import numpy as np
import torch

from .cam import explain_target, record_tokens
from .colormap import overlay_rgba
from .config import DISCLAIMER
from .imaging import DecodedImage, jpeg_data_url, png_data_url, preview_of

SUBTYPES = ("ductal", "lobular", "mucinous", "papillary")
DISPLAY = {"benign": "Benign", "ductal": "Ductal carcinoma", "lobular": "Lobular carcinoma",
           "mucinous": "Mucinous carcinoma", "papillary": "Papillary carcinoma"}
RAW_DECIMALS = 4


def _milliseconds(seconds):
    return int(round(seconds * 1000))


def log_odds(scores, index):
    """log p - log(1 - p) for one class of a (1, K) score row: the class logit when the row is one softmax.

    Grad-CAM needs a pre-softmax class score. The bundles return log-probabilities (seed ensembles average
    probabilities), so their log-odds plays that role. log(1 - p) is a logsumexp over the other classes, which
    stays finite and differentiable however confident the model is.
    """
    log_p = torch.log_softmax(scores.float(), dim=1)[0]
    others = torch.cat([log_p[:index], log_p[index + 1:]])
    return log_p[index] - torch.logsumexp(others, dim=0)


def _probabilities(gate, subtype):
    p_gate = torch.softmax(gate.detach().float().cpu().double(), dim=1)[0]
    p_sub = torch.softmax(subtype.detach().float().cpu().double(), dim=1)[0]
    return float(p_gate[1]), [float(v) for v in p_sub]


def cam_box(bundle, image_size, preview_size):
    """Map the region the encoders see (bundle.cam_box in photo pixels, default the whole photo) onto the preview."""
    width, height = image_size
    box = bundle.cam_box(width, height) if hasattr(bundle, "cam_box") else (0, 0, width, height)
    sx, sy = preview_size[0] / width, preview_size[1] / height
    x0, y0, x1, y1 = box
    return (max(0, round(x0 * sx)), max(0, round(y0 * sy)),
            min(preview_size[0], round(x1 * sx)), min(preview_size[1], round(y1 * sy)))


def _forward(bundle, inputs, layers, explain):
    if not explain:
        with torch.inference_mode():
            gate, subtype = bundle.forward(inputs)
        return gate, subtype, {}
    with torch.enable_grad(), record_tokens(layers) as captured:
        gate, subtype = bundle.forward(inputs)
    return gate, subtype, captured


def predict(bundle, spec, model_id, decoded: DecodedImage, filename, explain=True, method="gradcam"):
    started = time.perf_counter()
    warnings = list(decoded.warnings)
    layers = bundle.cam_layers() if explain else {}
    inputs = bundle.preprocess(decoded.rgb)
    gate, subtype, captured = _forward(bundle, inputs, layers, explain)
    p_malignant, p_subtype = _probabilities(gate, subtype)
    encoded = time.perf_counter()

    malignant = p_malignant >= spec.threshold
    top = int(np.argmax(p_subtype))
    final = SUBTYPES[top] if malignant else "benign"
    # Probability of the answer actually given: P(benign), or P(malignant) x P(subtype | malignant).
    confidence = p_malignant * p_subtype[top] if malignant else 1 - p_malignant
    preview = preview_of(decoded.rgb)

    explain_started = time.perf_counter()
    heatmaps = []
    if explain:
        box = cam_box(bundle, decoded.size, preview.size)
        region = [round(box[0] / preview.size[0], RAW_DECIMALS), round(box[1] / preview.size[1], RAW_DECIMALS),
                  round(box[2] / preview.size[0], RAW_DECIMALS), round(box[3] / preview.size[1], RAW_DECIMALS)]
        # As in standard Grad-CAM, each map explains the class the model actually chose at that step.
        step1_target = ("malignant", log_odds(gate, 1)) if malignant else ("benign", log_odds(gate, 0))
        for target, score in (step1_target, (SUBTYPES[top], log_odds(subtype, top))):
            grid = explain_target(score, captured, layers, method)
            if grid is None:
                warnings.append(f"No {method} map could be computed for '{target}' with this model.")
                continue
            heatmaps.append({"target": target, "method": method,
                             "overlay": png_data_url(overlay_rgba(grid, preview.size, box)),
                             "raw": np.round(grid, RAW_DECIMALS).tolist(), "region": region})
        if box != (0, 0, preview.size[0], preview.size[1]):
            width_share = round(100 * (box[2] - box[0]) / preview.size[0])
            height_share = round(100 * (box[3] - box[1]) / preview.size[1])
            warnings.append(f"The model sees only the central {width_share}% of the photo's width and "
                            f"{height_share}% of its height; the heatmap view is cropped to that region.")
        if not malignant:
            warnings.append(f"The {SUBTYPES[top]} map is shown for reference only; step 2 was not applied.")
    explained = time.perf_counter()
    warnings.append(DISCLAIMER)

    return {
        "id": str(uuid.uuid4()),
        "model_id": model_id,
        "filename": filename,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "image": {"width": decoded.size[0], "height": decoded.size[1], "preview": jpeg_data_url(preview)},
        "step1": {"label": "malignant" if malignant else "benign", "p_malignant": p_malignant,
                  "threshold": spec.threshold},
        "step2": {"applied": bool(malignant), "label": SUBTYPES[top] if malignant else None,
                  "probabilities": dict(zip(SUBTYPES, p_subtype))},
        "final": {"label": final, "display": DISPLAY[final], "confidence": confidence},
        "heatmaps": heatmaps,
        "timing_ms": {"total": _milliseconds(time.perf_counter() - started),
                      "encode": _milliseconds(encoded - started),
                      "explain": _milliseconds(explained - explain_started)},
        "warnings": warnings,
    }
