"""Recount every saved arm from probabilities: one decision per photo."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

NAMES = ("benign", "ductal", "lobular", "mucinous", "papillary")


def scores(y, pm, ps):
    d = np.where(pm >= .5, ps.argmax(1) + 1, 0)
    out = {"five": 100 * (d == y).mean(), "binary": 100 * ((d > 0) == (y > 0)).mean(),
           "macro_f1": f1_score(y, d, average="macro", labels=range(5), zero_division=0),
           "same_gate_always_ductal": 100 * (np.where(pm >= .5, 1, 0) == y).mean(),
           "perfect_gate": 100 * np.where(y > 0, ps.argmax(1) + 1 == y, True).mean(),
           "five_correct": int((d == y).sum()), "binary_correct": int(((d > 0) == (y > 0)).sum()), "photos": len(y)}
    for c, name in enumerate(NAMES):
        out["recall_" + name] = 100 * (d[y == c] == c).mean() if (y == c).any() else np.nan
    return out


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def summarize(files, pooled):
    parts = [load(f) for f in files]
    arms = [k[:-4] for k in parts[0] if k.endswith("__pm")]
    for part in parts:
        if np.intersect1d(part["fit"], part["held"]).size:
            raise ValueError("Fitting and held photos overlap")
    if pooled:
        held = np.concatenate([p["held"] for p in parts])
        if len(np.unique(held)) != len(held):
            raise ValueError("A photo was scored twice")
        y = np.concatenate([p["y5"] for p in parts])
        join = lambda a: [np.concatenate([p[a + s] for p in parts]) for s in ("__pm", "__ps")]
        rows = [{"arm": a, **scores(y, *join(a))} for a in arms]
    else:
        rows = []
        for a in arms:
            table = pd.DataFrame([scores(p["y5"], p[a + "__pm"], p[a + "__ps"]) for p in parts])
            rows.append({"arm": a, **table.mean().to_dict(), "five_sd": table.five.std(ddof=1), "splits": len(parts)})
    return pd.DataFrame(rows).sort_values("five", ascending=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expected = {"zip": 10, "zipexact": 10, "group": 10, "random": 1}
    for protocol, count in expected.items():
        files = [args.results / f"{protocol}-{i}.npz" for i in range(count)]
        if not all(f.exists() for f in files):
            print("incomplete", protocol, [f.name for f in files if not f.exists()])
            continue
        table = summarize(files, not protocol.startswith("zip"))
        table.to_csv(args.output / f"{protocol}.csv", index=False)
        print("\n==", protocol)
        print(table.drop(columns=[c for c in ("five_correct", "binary_correct", "photos", "splits") if c in table]).round(3).to_string(index=False))
        if protocol == "group":
            parts = [load(f) for f in files]
            y = np.concatenate([q["y5"] for q in parts])
            matrices = {}
            for arm in ("final_uni", "final_hybrid", "linear_h1", "svm_uni"):
                pm, ps = (np.concatenate([q[arm + s] for q in parts]) for s in ("__pm", "__ps"))
                matrices[arm] = confusion_matrix(y, np.where(pm >= .5, ps.argmax(1) + 1, 0), labels=range(5)).tolist()
            (args.output / "group-confusions.json").write_text(json.dumps(matrices, indent=1))
            print(matrices)


if __name__ == "__main__":
    main()
