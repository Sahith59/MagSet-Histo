"""Fit the interim deployment bundles on frozen features of all 7,909 BreakHis photos.

Reuses magset/image_hybrid.py NativeHeads (H1 weighting, logistic C=10) and exports the fitted
coefficients into torch ProbeHeads, then checks that torch reproduces sklearn on every photo.
Needs pandas and scikit-learn (cluster venv, or `pip install pandas scikit-learn` locally).

python app/api/tools/fit_interim.py --manifest M --uni-cache uni2.npz --conch-cache conch_native.npz \
    --means means.csv --by-split by-split.csv --output-root .local/bundles
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from safetensors.torch import save_file
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "app/api")]

from magset.image_hybrid import NativeHeads, dual_predictions, linked_groups  # noqa: E402
from magset.native_fields import CONCH_SHA256, UNI_SHA256  # noqa: E402
from breakhis_api.interim.heads import ProbeHeads, fused_logits, single_logits  # noqa: E402

LABELS = {"A": 0, "F": 0, "PT": 0, "TA": 0, "DC": 1, "LC": 2, "MC": 3, "PC": 4}
PHOTOS = 7909
ARMS = {"uni2h": "uni_svm", "uni2h-conch": "joint_svm"}
MAX_PROBABILITY_DELTA = 1e-5


def digest(path):
    result = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def load_cache(path, canonical_paths):
    """Same checks as scripts/run_breakhis_image_hybrid.py load_cache."""
    with np.load(path, allow_pickle=True) as archive:
        paths = archive["paths"].astype(str)
        if len(paths) != len(canonical_paths) or any(a != b and not a.endswith("/" + b)
                                                     for a, b in zip(paths, canonical_paths)):
            raise ValueError(f"{Path(path).name} paths differ from canonical image order")
        matrix = archive["feats"]
        if matrix.ndim != 2 or matrix.shape[0] != len(paths) or not np.isfinite(matrix).all():
            raise ValueError(f"{Path(path).name} feature integrity check failed")
        return matrix.astype(np.float32)


def export(heads: NativeHeads, width: int) -> ProbeHeads:
    module = ProbeHeads(width)
    state = {
        "mean": torch.as_tensor(heads.space.mean, dtype=torch.float32),
        "scale": torch.as_tensor(heads.space.scale, dtype=torch.float32),
        "gate.weight": torch.as_tensor(heads.gate.coef_, dtype=torch.float32),
        "gate.bias": torch.as_tensor(heads.gate.intercept_, dtype=torch.float32),
        "subtype.weight": torch.as_tensor(heads.subtype.coef_, dtype=torch.float32),
        "subtype.bias": torch.as_tensor(heads.subtype.intercept_, dtype=torch.float32),
    }
    if not np.array_equal(heads.gate.classes_, [0, 1]) or not np.array_equal(heads.subtype.classes_, [0, 1, 2, 3]):
        raise ValueError("Unexpected class order in the fitted probes")
    module.load_state_dict(state, strict=True)
    return module.eval()


def torch_probabilities(logits):
    gate, subtype = logits
    return torch.softmax(gate.double(), 1)[:, 1].numpy(), torch.softmax(subtype.double(), 1).numpy()


def compare(name, reference, candidate):
    (pm_ref, ps_ref), (pm, ps) = reference, candidate
    delta = max(float(np.abs(pm_ref - pm).max()), float(np.abs(ps_ref - ps).max()))
    route_ref, route = pm_ref >= 0.5, pm >= 0.5
    final_ref = np.where(route_ref, ps_ref.argmax(1) + 1, 0)
    final = np.where(route, ps.argmax(1) + 1, 0)
    report = {"photos": int(len(pm)), "max_probability_delta": delta,
              "five_category_changes": int((final_ref != final).sum())}
    if delta > MAX_PROBABILITY_DELTA:
        raise ValueError(f"{name}: torch heads differ from sklearn by {delta:.2e}: {report}")
    return report


def evaluation_block(model_id, means, by_split):
    arm = ARMS[model_id]
    row = means[(means.role == "test") & (means.arm == arm)]
    splits = by_split[(by_split.role == "test") & (by_split.arm == arm)]
    if len(row) != 1 or len(splits) != 10:
        raise ValueError(f"Expected one mean row and 10 test splits for {arm}")
    row = row.iloc[0]
    family = ("the two-step RBF SVM on the same frozen UNI2-h CLS features" if model_id == "uni2h" else
              "the two-step RBF SVM on the same frozen UNI2-h CLS + CONCH features, joined into one SVM")
    return {
        "protocol": "Lang et al. SPIE 2021 patient split; held-out 30% cut into 15% validation and 15% test; "
                    "mean over 10 test splits",
        "unit": "photo",
        "splits": 10,
        "five_category_accuracy": round(float(row.five) / 100, 4),
        "binary_accuracy": round(float(row.binary) / 100, 4),
        "macro_f1": round(float(row.macro_f1), 4),
        "per_class_recall": {name: round(float(row[f"recall_{key}"]) / 100, 4) for name, key in (
            ("benign", "benign"), ("ductal", "DC"), ("lobular", "LC"), ("mucinous", "MC"), ("papillary", "PC"))},
        "sd_five_category": round(float(splits.five.std(ddof=1)) / 100, 4),
        "notes": [
            f"Closest measured equivalent: {family} (arm {arm}), not this exact logistic head.",
            "This deployment model was refit on all 7,909 BreakHis photos, so no held-out estimate exists for it. "
            "A BreakHis photo you upload was part of its training data.",
            "Accuracies and recalls are fractions of test photos; the SD is the sample SD over the 10 test splits.",
            "Related filename stems can cross train and test in these splits (Lang counts patient IDs).",
        ],
    }


COMMON_LIMITS = [
    "Interim deployment model, to be replaced by a research bundle when one is delivered.",
    "Fit on BreakHis only: one lab, 82 patients, H&E at 40x-400x, 700x460 photos. Other scanners, stains, "
    "sites or magnifications are untested.",
    "Lobular, mucinous and papillary carcinoma recall is low: the Lang training splits hold only 3 LC, 7 MC "
    "and 4 PC patients.",
    "The encoders see only the central square of the photo.",
    "Grad-CAM maps show which image tokens moved the score, not a segmentation of tumor.",
]


def card(model_id, evaluation):
    uni_input = ("Resize the short side to 224 px (bilinear), center-crop 224x224, ImageNet normalization "
                 "(magset/native_fields.py).")
    rules = [
        {"step": "Step 1: benign vs malignant", "detail": "Malignant when P(malignant) >= 0.5."},
        {"step": "Step 2: carcinoma type", "detail": "Ductal, lobular, mucinous or papillary, fit on malignant "
                                                     "photos only; applied only when step 1 says malignant."},
    ]
    if model_id == "uni2h":
        return {
            "name": "UNI2-h (interim deployment model)",
            "encoders": ["UNI2-h"],
            "summary": "Interim deployment model: frozen UNI2-h features of the central square of one photo, "
                       "a logistic benign/malignant gate, then a logistic four-way carcinoma head.",
            "architecture": [
                {"step": "Input", "detail": uni_input},
                {"step": "Encoder", "detail": "UNI2-h ViT-g/14 with 8 register tokens, frozen; CLS token (1,536)."},
                {"step": "Heads", "detail": "Per-feature standardization, unit length, then logistic regression "
                                            "(C=10) with class- and specimen-balanced weights for each step."},
                *rules,
                {"step": "Explanation", "detail": "Grad-CAM or Grad-CAM++ on the 16x16 patch tokens entering "
                                                  "UNI2-h's last block."},
            ],
            "evaluation": evaluation,
            "limitations": COMMON_LIMITS,
        }
    return {
        "name": "UNI2-h + CONCH (interim deployment model)",
        "encoders": ["UNI2-h", "CONCH"],
        "summary": "Interim deployment model: frozen UNI2-h and CONCH features of the central square of one "
                   "photo, one logistic head pair per encoder, probabilities fused late.",
        "architecture": [
            {"step": "Input", "detail": "UNI2-h: " + uni_input + " CONCH: resize the short side to 448 px "
                                        "(bicubic), center-crop 448x448, CONCH's own normalization."},
            {"step": "Encoders", "detail": "UNI2-h CLS (1,536) and CONCH ViT-B/16 image embedding before the "
                                           "contrastive projection (512), both frozen."},
            {"step": "Heads", "detail": "Per encoder: standardization, unit length, logistic gate and four-way "
                                        "logistic subtype head (C=10, class- and specimen-balanced weights)."},
            {"step": "Fusion", "detail": "P(malignant) = 0.8 UNI2-h + 0.2 CONCH; subtype probabilities = "
                                         "0.65 UNI2-h + 0.35 CONCH."},
            *rules,
            {"step": "Explanation", "detail": "Grad-CAM or Grad-CAM++ on UNI2-h (16x16) and CONCH (28x28) patch "
                                              "tokens, each normalized, averaged on the 16x16 grid."},
        ],
        "evaluation": evaluation,
        "limitations": COMMON_LIMITS,
    }


def write_bundle(folder: Path, model_id, tensors, encoders, receipt, evaluation):
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(folder / "heads.safetensors"),
              metadata={"format": "breakhis-interim-heads-v1", "model_id": model_id})
    spec = {"format": "breakhis-app-bundle-v1", "id": model_id,
            "python": "breakhis_api.interim.bundle:InterimBundle",
            "encoders": encoders, "threshold": 0.5, "card": card(model_id, evaluation)}
    (folder / "bundle.json").write_text(json.dumps(spec, indent=2) + "\n")
    receipt = {**receipt, "heads_sha256": digest(folder / "heads.safetensors")}
    (folder / "fit.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("manifest", "uni-cache", "conch-cache", "means", "by-split", "output-root"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()

    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    if len(rows) != PHOTOS:
        raise ValueError(f"Expected {PHOTOS} photos, found {len(rows)}")
    paths = rows.relative_path.to_numpy(dtype=str)
    uni, conch = load_cache(args.uni_cache, paths), load_cache(args.conch_cache, paths)
    with np.load(args.conch_cache, allow_pickle=False) as archive:
        groups = linked_groups(rows.patient_group_conservative.to_numpy(), archive["pixels"])
    y5 = rows.subtype_code.map(LABELS).to_numpy(np.int64)
    zoom = rows.magnification.to_numpy()
    if uni.shape != (PHOTOS, 1536) or conch.shape != (PHOTOS, 512):
        raise ValueError("Unexpected feature widths")

    fitted = {"uni": NativeHeads.fit(uni, y5, groups, zoom, use_landmarks=False),
              "conch": NativeHeads.fit(conch, y5, groups, zoom, use_landmarks=False)}
    modules = {"uni": export(fitted["uni"], 1536), "conch": export(fitted["conch"], 512)}
    sk = {}
    for (name, heads), x in zip(fitted.items(), (uni, conch)):
        gate, subtypes = heads.predict(x)
        sk[name] = (gate, subtypes["linear"])
    with torch.no_grad():
        u, c = torch.as_tensor(uni), torch.as_tensor(conch)
        checks = {
            "uni2h": compare("uni2h", sk["uni"], torch_probabilities(single_logits(modules["uni"], u))),
            "uni2h-conch": compare("uni2h-conch",
                                   dual_predictions((sk["uni"][0], {"linear": sk["uni"][1]}),
                                                    (sk["conch"][0], {"linear": sk["conch"][1]}))["hybrid_linear"],
                                   torch_probabilities(fused_logits(modules["uni"], modules["conch"], u, c))),
        }

    receipt = {
        "role": "interim deployment fit on all photos (no held-out rows)",
        "photos": PHOTOS, "linked_groups": int(len(np.unique(groups))),
        "classes": {str(k): int(v) for k, v in zip(*np.unique(y5, return_counts=True))},
        "manifest_sha256": digest(args.manifest), "uni_cache_sha256": digest(args.uni_cache),
        "conch_cache_sha256": digest(args.conch_cache), "fit_script_sha256": digest(Path(__file__)),
        "probe": "magset.image_hybrid.NativeHeads(use_landmarks=False): NativeSpace + fit_probe (C=10, lbfgs)",
        "probe_iterations": {name: {"gate": int(h.gate.n_iter_.max()), "subtype": int(h.subtype.n_iter_.max())}
                             for name, h in fitted.items()},
    }
    means, by_split = pd.read_csv(args.means), pd.read_csv(args.by_split)
    prefixed = {f"{name}.{key}": value for name, module in modules.items()
                for key, value in module.state_dict().items()}
    for model_id in ("uni2h", "uni2h-conch"):
        keep = ("uni.",) if model_id == "uni2h" else ("uni.", "conch.")
        tensors = {k: v for k, v in prefixed.items() if k.startswith(keep)}
        encoders = {"uni2h": UNI_SHA256, "conch": CONCH_SHA256 if model_id == "uni2h-conch" else None}
        write_bundle(args.output_root / f"interim-{model_id}", model_id, tensors, encoders,
                     {**receipt, "model_id": model_id, "torch_vs_sklearn": checks[model_id]},
                     evaluation_block(model_id, means, by_split))
    print(json.dumps({"checks": checks, "output_root": str(args.output_root)}, indent=2))


if __name__ == "__main__":
    main()
