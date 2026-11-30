"""Frozen paired photo/case diagnostic on the native H1 training-side development folds."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from magset.image_hybrid import linked_groups
from magset.native_fields import digest
from magset.shared_hierarchy import SharedHierarchy, final_labels, training_loss, zoom_masks
from scripts.replay_native_hybrid import CACHE_DIGESTS, GOLD, source_data
from scripts.run_breakhis_image_hybrid import LABELS, MANIFEST_SHA256, load_cache


ZOOMS = (40, 100, 200, 400)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def build_cases(ids, zoom, labels, feature, ix):
    keys = np.unique(ids[ix])
    data, truth, members = [], [], []
    for key in keys:
        group = ix[ids[ix] == key]
        bins = [group[zoom[group] == z] for z in ZOOMS]
        require(all(len(b) for b in bins) and sum(map(len, bins)) == len(group), "Incomplete case/zoom membership")
        target = np.unique(labels[group])
        require(len(target) == 1, "Raw case identifier contains multiple targets")
        truth.append(int(target[0]))
        data.append([feature[b].mean(axis=0, dtype=np.float64) for b in bins])
        members.append(bins)
    return keys, np.asarray(data), np.asarray(truth), members


def train_casefirst(views, truth, masks, checkpoint):
    mean = torch.from_numpy(views.mean(0).astype(np.float32))
    sd = views.std(0)
    scale = torch.from_numpy(np.where(sd < 1e-6, 1., sd).astype(np.float32))
    torch.manual_seed(812)
    model = SharedHierarchy(mean, scale, 32, .2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    inputs = torch.from_numpy(views.astype(np.float32))
    target = torch.from_numpy(truth)
    history = []
    for _ in range(10):
        model.train()
        optimizer.zero_grad()
        loss = training_loss(model(inputs, masks), target)
        require(torch.isfinite(loss).item(), "Nonfinite loss")
        history.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    torch.save({"epoch": 10, "seed": 812, "state_dict": model.state_dict()}, checkpoint)
    replay = SharedHierarchy(mean, scale, 32, .2)
    replay.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
    return model.eval(), replay.eval(), history


@torch.inference_mode()
def evaluate(model, views, feature, zoom, ix, masks):
    cases = model(torch.from_numpy(views.astype(np.float32)), masks)
    photos = torch.empty((len(ix), 5), dtype=torch.float32)
    for j, z in enumerate(ZOOMS):
        where = np.flatnonzero(zoom[ix] == z)
        if len(where):
            fields = torch.from_numpy(feature[ix[where]].astype(np.float32))
            blanks = torch.zeros((len(fields), 4, fields.shape[1]))
            blanks[:, j] = fields
            photos[where] = model(blanks, masks[j:j + 1])[:, 0]
    return photos.numpy(), cases.numpy()


def route(pm, ps):
    return np.where(pm >= .5, ps.argmax(axis=-1) + 1, 0)


def summary(batch):
    y, c = batch["photo_truth"], batch["case_truth"]
    ids, zoom = batch["photo_case"], batch["photo_zoom"]
    rows = []
    for name in ("casefirst", "h1"):
        f = batch[name + "_photo_label"]
        case = batch[name + "_case_mask_label"]
        photo_hits = np.stack((f == y, (f > 0) == (y > 0)), axis=1)
        rate = np.mean([np.mean([photo_hits[(ids == key) & (zoom == z)].mean(0) for z in ZOOMS], axis=0)
                        for key in batch["case_id"]], axis=0)
        case_hits = np.stack((case == c[:, None], (case > 0) == (c[:, None] > 0)), axis=-1)
        for endpoint, hit in (("photo", photo_hits), ("all_four_zooms", case_hits[:, -1, :]),
                              ("all_15_masks", case_hits.reshape(-1, 2))):
            total = len(hit)
            eh, bh = hit.sum(axis=0).tolist()
            rows.append(dict(model=name, endpoint=endpoint, count=total, exact=eh, binary=bh,
                             exact_percent=100 * eh / total, binary_percent=100 * bh / total))
        rows.append(dict(model=name, endpoint="photo_equal_case_equal_zoom", count="", exact="", binary="",
                         exact_percent=100 * rate[0], binary_percent=100 * rate[1]))
    return rows


def run(args):
    rows, roles, gold, eligible = source_data(args)
    paths = rows.relative_path.to_numpy(dtype=str)
    ids = rows.case_id_raw.to_numpy(dtype=str)
    y = rows.subtype_code.map(LABELS).to_numpy(dtype=np.int64)
    zoom = rows.magnification.to_numpy(dtype=int)
    for name, cache in (("uni", args.uni_cache), ("conch", args.conch_cache)):
        require(digest(cache) == CACHE_DIGESTS[name], "Cached reader differs: " + name)
    matrix = load_cache(args.uni_cache, paths)
    require(matrix.shape == (7909, 1536), "Wrong native width or row count")
    with np.load(args.conch_cache, allow_pickle=False) as src:
        np.testing.assert_array_equal(src["paths"], paths)
        pixels = src["pixels"]
    groups = linked_groups(rows.patient_group_conservative.to_numpy(), pixels)
    require(len(set(ids[eligible])) == 53 and len(set(groups[eligible])) == 47, "Unexpected case population")
    n = len(rows)
    hpm, hps = np.full(n, np.nan), np.full((n, 4), np.nan)
    hpm[gold["idx"]], hps[gold["idx"]] = gold["native_h1__pm"], gold["native_h1__ps"]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    masks = zoom_masks()
    np.testing.assert_array_equal(masks[:4], np.eye(4, dtype=bool))
    folds, evidence = [], []
    args.output.mkdir(parents=True, exist_ok=False)
    for fold, role in enumerate(roles):
        fit, held = np.asarray(role["train_idx"]), np.asarray(role["eval_idx"])
        for identity in (ids, groups, pixels):
            require(not np.intersect1d(identity[fit], identity[held]).size, "Grouped fold overlap")
        train_ids, train, train_y, _ = build_cases(ids, zoom, y, matrix, fit)
        test_ids, test, test_y, members = build_cases(ids, zoom, y, matrix, held)
        checkpoint = args.output / f"fold-{fold}.pt"
        model, replay, loss = train_casefirst(train, train_y, masks, checkpoint)
        photo_logits, case_logits = evaluate(model, test, matrix, zoom, held, masks)
        for before, after in zip((photo_logits, case_logits), evaluate(replay, test, matrix, zoom, held, masks)):
            np.testing.assert_array_equal(before, after)
        zpm = np.asarray([[hpm[b].mean() for b in bins] for bins in members])
        zps = np.asarray([[hps[b].mean(0) for b in bins] for bins in members])
        pm = np.stack([zpm[:, mask].mean(axis=1) for mask in masks.numpy()], axis=1)
        ps = np.stack([zps[:, mask].mean(axis=1) for mask in masks.numpy()], axis=1)
        folds.append({
            "photo_idx": held, "photo_truth": y[held], "photo_case": ids[held], "photo_zoom": zoom[held],
            "photo_fold": np.full(len(held), fold), "case_id": test_ids, "case_truth": test_y,
            "case_fold": np.full(len(test_ids), fold), "casefirst_photo_logits": photo_logits,
            "casefirst_case_mask_logits": case_logits, "h1_photo_pm": hpm[held], "h1_photo_ps": hps[held],
            "h1_case_mask_pm": pm, "h1_case_mask_ps": ps,
            "casefirst_photo_label": final_labels(torch.from_numpy(photo_logits)).numpy(),
            "casefirst_case_mask_label": final_labels(torch.from_numpy(case_logits)).numpy(),
            "h1_photo_label": route(hpm[held], hps[held]), "h1_case_mask_label": route(pm, ps),
        })
        evidence.append({"fold": fold, "train_fields": len(fit), "eval_fields": len(held),
                         "train_cases": len(train_ids), "eval_cases": len(test_ids),
                         "train_groups": len(set(groups[fit])), "eval_groups": len(set(groups[held])),
                         "train_idx": fit.tolist(), "eval_idx": held.tolist(), "train_case_ids": train_ids.tolist(),
                         "eval_case_ids": test_ids.tolist(), "loss": loss, "checkpoint_sha256": digest(checkpoint)})
    batch = {key: np.concatenate([d[key] for d in folds]) for key in folds[0]}
    np.testing.assert_array_equal(np.sort(batch["photo_idx"]), eligible)
    require(len(np.unique(batch["case_id"])) == len(batch["case_id"]) == 53, "Repeated held case")
    require(batch["casefirst_case_mask_label"].shape == (53, 15), "Wrong case/mask coverage")
    archive = args.output / "predictions.npz"
    np.savez_compressed(archive, masks=masks.numpy(), **batch)
    report = summary(batch)
    checks = {r["endpoint"]:(r["exact"],r["binary"]) for r in report if r["model"] == "h1"}
    require(checks["photo"] == (3571, 4774) and checks["all_four_zooms"] == (40, 51), "Prior H1 totals changed")
    with (args.output / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=report[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    code = Path(__file__).resolve().parents[1]
    source_files = ("scripts/compare_casefirst_on_photo_roles.py", "docs/BREAKHIS_CASE_UNIT_PROTOCOL.md",
                    "magset/shared_hierarchy.py", "scripts/replay_native_hybrid.py", "scripts/run_shared_hierarchy.py",
                    "configs/breakhis-shared-hierarchy-v1.json", "scripts/run_breakhis_image_hybrid.py")
    receipt = {"job": os.environ.get("SLURM_JOB_ID"), "torch": str(torch.__version__), "source": {
        name: digest(code / name) for name in source_files}, "gold": GOLD, "caches": CACHE_DIGESTS,
        "manifest_sha256": MANIFEST_SHA256, "checkpoints_replay_exact": True, "folds": evidence,
        "predictions_sha256": digest(archive), "scores_sha256": digest(args.output / "scores.csv")}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "gold", "uni-cache", "conch-cache", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    run(p.parse_args())
