"""R2: validation-only logistic probes that compare frozen UNI2-h readouts (clean photos, all 10 Lang splits)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from magset.r2_heads import balanced_weights, decide
from scripts.r2_score import metrics


def readout_sets(field, lang, native):
    nat = np.load(native / "v0-field_uni.npy").astype(np.float32)
    tiles = np.load(native / "v0-tile_uni.npy", mmap_mode="r")
    tile_mean = np.stack([tiles[:, :, k].astype(np.float32).mean(1) for k in (2, 6, 7)], 1)
    return {
        "field224x336_cls": np.load(field / "v0-uni_vec.npy").astype(np.float32),
        "lang224_cls": np.load(lang / "v0-uni_vec.npy").astype(np.float32),
        "native_cls": nat[:, 6], "native_mean": nat[:, 7], "native_reg": nat[:, 8],
        "native_cls12": nat[:, 0], "native_cls16": nat[:, 2], "native_cls20": nat[:, 4], "native_mean16": nat[:, 3],
        "native_cls_l3": nat[:, [2, 4, 6]].reshape(len(nat), -1),
        "tiles_cls16": tile_mean[:, 0], "tiles_cls": tile_mean[:, 1], "tiles_mean": tile_mean[:, 2],
    }


def probe(x, y, groups, results, c):
    records = []
    for split in range(10):
        with np.load(results / f"lang-{split}.npz") as z:
            fit, held, n = z["fit"], z["held"], int(z["n_val"])
        val = held[:n]
        scaler = StandardScaler().fit(x[fit])
        xf, xv = scaler.transform(x[fit]), scaler.transform(x[val])
        yf, g = y[fit], groups[fit]
        mal = yf > 0
        gate = LogisticRegression(C=c, max_iter=500).fit(xf, mal.astype(int), sample_weight=balanced_weights(mal.astype(int), g, "sqrt"))
        sub = LogisticRegression(C=c, max_iter=500).fit(xf[mal], yf[mal] - 1, sample_weight=balanced_weights(yf[mal] - 1, g[mal], "sqrt"))
        records.append(metrics(y[val], decide(gate.predict_proba(xv)[:, 1], sub.predict_proba(xv))))
    return pd.DataFrame(records).mean(numeric_only=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "field", "lang", "native", "results"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--c", type=float, nargs="+", default=[.001, .01])
    args = p.parse_args()
    from scripts.run_breakhis_image_hybrid import LABELS
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    y, groups = rows.subtype_code.map(LABELS).to_numpy(), rows.case_id_raw.to_numpy()
    for name, x in readout_sets(args.field, args.lang, args.native).items():
        for c in args.c:
            m = probe(x, y, groups, args.results, c)
            print(name, c, {k: round(float(m[k]), 2) for k in ("five", "binary", "recall_benign", "recall_DC", "recall_LC", "recall_MC", "recall_PC")}, flush=True)


if __name__ == "__main__":
    main()
