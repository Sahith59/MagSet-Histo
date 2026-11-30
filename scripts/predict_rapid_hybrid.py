"""Score unlabeled field images with trusted, receipt-bound BreakHis rapid-study checkpoints."""
import argparse
from copy import copy
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

import joblib
import numpy as np
from torchvision.transforms import Compose

from magset.hybrid_retrieval import predict_retrieval
from magset.hybrid_svm import KernelHead
from magset.native_fields import FieldReaders, digest
from magset.native_hybrid import LABELS, NativeHybrid, decisions
from scripts.cache_hybrid_views import select_view


METHODS = ("native_h1", "center_svm_joint", "retrieval_joint", "texture_svm_joint", "center_full_joint")
RECOVERY_SHA256 = "d8f7680a7493163820c78f9d30e533341b02713fe17c3cb21a3347ee174a5eb8"


def read_json(path):
    return json.loads(path.read_text())


def verify_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def selected_method(requested, decision):
    if decision is None:
        if requested not in METHODS:
            raise ValueError("Provide the verified decision or an explicit method")
        return requested
    if decision.get("accepted") is not True or "selected" not in decision:
        raise ValueError("Expected an accepted rapid-study decision")
    selected = decision["selected"]
    if selected is None:
        if any(row["eligible"] for row in decision["candidates"].values()):
            raise ValueError("Empty selection with an eligible candidate")
        selected = "native_h1"
    else:
        candidate = decision["candidates"].get(selected, {})
        checks = candidate.get("checks", {})
        if (selected not in METHODS[1:] or candidate.get("eligible") is not True or
                not checks or not all(value is True for value in checks.values())):
            raise ValueError("The selected method did not qualify")
    if requested is not None and requested != selected:
        raise ValueError("Requested method differs from the accepted decision")
    return selected


def fit_role(receipt, path, method, decision, decision_path):
    if receipt["mode"] == "fold" and receipt["fold"] in range(4) and receipt["selected"] is None:
        if decision is not None:
            matching = [r["fit_sha256"] for r in decision["fold_evidence"] if r["fold"] == receipt["fold"]]
            if len(matching) != 1:
                raise ValueError("Decision lacks a unique receipt for this fold")
            verify_hash(path, matching[0])
        return f"fold-{receipt['fold']}"
    if receipt["mode"] == "followup" and receipt["selected"] == method:
        if decision_path is not None:
            verify_hash(decision_path, receipt["decision_sha256"])
        return "development-refit"
    raise ValueError("Fit receipt role or selected follow-up method differs")


@dataclass
class Scorer:
    method: str
    native: NativeHybrid
    typer: object = None
    gate: KernelHead | None = None

    def predict(self, center, texture=None):
        if self.gate is None:
            pm, native_ps = self.native.predict(*center)
        else:
            pm = self.gate.predict_scores(center)
        if self.method == "native_h1":
            ps = native_ps
        elif self.method == "retrieval_joint":
            ps = predict_retrieval(self.typer, *center)
        else:
            blocks = texture if self.method == "texture_svm_joint" else center
            ps = self.typer.predict_scores(blocks)
        if (pm.shape != (len(center[0]),) or ps.shape != (len(pm), 4)
                or not np.isfinite(pm).all() or not np.isfinite(ps).all()
                or not ((pm >= 0) & (pm <= 1)).all() or not ((ps >= 0) & (ps <= 1)).all()
                or not np.allclose(ps.sum(axis=1), 1., atol=1e-7, rtol=0)):
            raise ValueError("Invalid rapid-study scores")
        return pm, ps


def load_scorer(native_path, requested=None, fit_dir=None, decision_path=None, recovery=None):
    decision = read_json(decision_path) if decision_path else None
    method = selected_method(requested, decision)
    required = []
    if method != "native_h1":
        required = (["center_svm_joint.joblib", "gate_joint.joblib"] if method == "center_full_joint"
                    else [method + ".joblib"])

    if fit_dir is not None:
        fit_path = fit_dir / "fit.json"
        receipt = read_json(fit_path)
        role = fit_role(receipt, fit_path, method, decision, decision_path)
        verify_hash(native_path, receipt["native_checkpoint_sha256"])
        for name in required:
            verify_hash(fit_dir / name, receipt["artifacts"][name])
    elif method == "native_h1" and recovery is not None:
        verify_hash(recovery, RECOVERY_SHA256)
        native_hash = digest(native_path)
        roles = [r for r, v in read_json(recovery)["models"].items() if v["sha256"] == native_hash]
        if len(roles) != 1:
            raise ValueError("Native H1 checkpoint has no unique role in the recovered registry")
        role = roles[0]
    else:
        raise ValueError("Supply a fit directory, or the recovered registry for native_h1")

    # Trusted project joblibs only. Verify every required artifact before loading any.
    native = NativeHybrid.load(native_path)
    if native.training["role"] != role:
        raise ValueError("Native model role differs from its receipt")
    scorer = Scorer(method, native)
    if required:
        scorer.typer = joblib.load(fit_dir / required[0])
        if method != "retrieval_joint":
            if not isinstance(scorer.typer, KernelHead) or not np.array_equal(scorer.typer.estimator.classes_, [1, 2, 3, 4]):
                raise ValueError("Invalid four-way SVM subtype checkpoint")
    if method == "center_full_joint":
        scorer.gate = joblib.load(fit_dir / required[1])
        if not isinstance(scorer.gate, KernelHead) or not np.array_equal(scorer.gate.estimator.classes_, [0, 1]):
            raise ValueError("Invalid binary SVM checkpoint")
    return scorer


def encode_one_batch(readers, paths):
    (batch,) = readers.encode_batches(paths, batch_size=len(paths))
    return batch["uni"], batch["conch"]


def texture_blocks(readers, paths):
    views = []
    for view in range(5):
        transformed = copy(readers)
        transformed.transforms = [Compose([partial(select_view, view=view), native]) for native in readers.transforms]
        views.append(encode_one_batch(transformed, paths))
    blocks = []
    for overview, *details in zip(*views):
        tiles = np.stack(details, axis=1)
        blocks.extend((overview, tiles.mean(axis=1, dtype=np.float32), tiles.std(axis=1, dtype=np.float32, ddof=0)))
    return tuple(blocks)


def score_images(scorer, readers, paths, batch_size):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    subtype_kind = {
        "native_h1": "native_logistic_probability_blend",
        "retrieval_joint": "uncalibrated_softmax_similarity",
    }.get(scorer.method, "uncalibrated_softmax_svm_decision_scores")
    gate_kind = ("uncalibrated_sigmoid_svm_margin" if scorer.method == "center_full_joint"
                 else "native_logistic_probability_blend")
    for start in range(0, len(paths), batch_size):
        batch = paths[start:start + batch_size]
        center = encode_one_batch(readers, batch)
        texture = texture_blocks(readers, batch) if scorer.method == "texture_svm_joint" else None
        pm, ps = scorer.predict(center, texture)
        route, label = decisions(pm, ps)
        for path, binary, category, malignancy, scores in zip(batch, route, label, pm, ps):
            yield {"file": str(path), "method": scorer.method, "training_role": scorer.native.training["role"],
                   "binary": "malignant" if binary else "benign", "five_category": LABELS[category],
                   "malignancy_score": float(malignancy), "malignancy_score_kind": gate_kind,
                   "conditional_subtype_scores": dict(zip(LABELS[1:], map(float, scores))),
                   "conditional_subtype_score_kind": subtype_kind}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision", type=Path, help="Accepted verifier decision.json")
    parser.add_argument("--method", choices=METHODS, help="Explicit method, checked if a decision is also supplied")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fit-dir", type=Path, help="Fold or follow-up directory containing fit.json")
    source.add_argument("--recovery", type=Path, help="Pinned recovery.json, for native_h1 only")
    parser.add_argument("--native-checkpoint", "--checkpoint", type=Path, required=True)
    parser.add_argument("--uni-weights", type=Path, required=True)
    parser.add_argument("--conch-weights", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args(argv)
    scorer = load_scorer(args.native_checkpoint, args.method, args.fit_dir, args.decision, args.recovery)
    readers = FieldReaders(args.uni_weights, args.conch_weights)
    for record in score_images(scorer, readers, args.images, args.batch_size):
        print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
