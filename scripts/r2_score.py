"""R2 scoring. Development reads validation rows only; test rows are scored only through --open-test, which is logged."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

CLASSES = ("benign", "DC", "LC", "MC", "PC")
OPEN_LOG = Path(".local/r2/test-openings.json")
MAX_OPEN = 2


def decide(pm, ps, threshold=.5):
    return np.where(pm >= threshold, ps.argmax(1) + 1, 0)


def metrics(y, d):
    out = {"five": 100 * (d == y).mean(), "binary": 100 * ((d > 0) == (y > 0)).mean(),
           "mal_subtype_recall": 100 * (d[y > 0] == y[y > 0]).mean(),
           "macro_f1": f1_score(y, d, average="macro", labels=range(5), zero_division=0)}
    for c, n in enumerate(CLASSES):
        out["recall_" + n] = 100 * (d[y == c] == c).mean() if (y == c).any() else np.nan
    return out


def load(dirs, splits=range(10)):
    """dirs: list of (tag, folder). Returns per split dict with held, n_val, y5, patient and arms {tag:arm: (pm, ps)}."""
    out = []
    for split in splits:
        merged = None
        for tag, folder in dirs:
            with np.load(Path(folder) / f"lang-{split}.npz") as z:
                part = {k: z[k] for k in ("held", "n_val", "y5", "patient")}
                arms = {f"{tag}:{k[:-4]}": (z[k], z[k[:-4] + "__ps"]) for k in z.files if k.endswith("__pm")}
            if merged is None:
                merged = {**part, "n_val": int(part["n_val"]), "arms": {}}
            elif not np.array_equal(merged["held"], part["held"]) or merged["n_val"] != int(part["n_val"]):
                raise ValueError(f"Row order differs for {tag} split {split}")
            merged["arms"].update(arms)
        n = merged["n_val"]
        if set(merged["patient"][:n]) & set(merged["patient"][n:]):
            raise ValueError("Patient on both validation and test")
        out.append(merged)
    return out


def view(split, role):
    n = split["n_val"]
    part = slice(None, n) if role == "val" else slice(n, None)
    return split["y5"][part], {a: (pm[part], ps[part]) for a, (pm, ps) in split["arms"].items()}


def blend(arms, names, weights=None):
    w = np.ones(len(names)) / len(names) if weights is None else np.asarray(weights) / np.sum(weights)
    pm = sum(wi * arms[n][0] for wi, n in zip(w, names))
    ps = sum(wi * arms[n][1] for wi, n in zip(w, names))
    return pm, ps


def table(data, role, arms=None, threshold=.5):
    records = []
    for r, split in enumerate(data):
        y, preds = view(split, role)
        for arm in arms or preds:
            records.append({"arm": arm, "split": r, **metrics(y, decide(*preds[arm], threshold))})
    return pd.DataFrame(records)


def open_test(data, arch, arms, pools):
    """Score test rows for at most MAX_OPEN locked candidates per architecture and log the opening."""
    log = json.loads(OPEN_LOG.read_text()) if OPEN_LOG.exists() else []
    opened = {e["candidate"] for e in log if e["arch"] == arch}
    names = set(arms) | {f"nested[{p}]" for p in pools}
    if len(opened | names) > MAX_OPEN:
        raise PermissionError(f"Architecture {arch} already opened {sorted(opened)}")
    results = {}
    for arm in arms:
        t = table(data, "test", [arm])
        results[arm] = t
    for pool_name, pool in pools.items():
        records = []
        for r, split in enumerate(data):
            yv, pv = view(split, "val")
            best = max(pool, key=lambda a: (decide(*pv[a]) == yv).mean())
            yt, pt = view(split, "test")
            records.append({"arm": f"nested[{pool_name}]", "split": r, "chosen": best, **metrics(yt, decide(*pt[best]))})
        results[f"nested[{pool_name}]"] = pd.DataFrame(records)
    for name in names:
        log.append({"arch": arch, "candidate": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "pool": pools.get(name[7:-1]) if name.startswith("nested[") else None})
    OPEN_LOG.parent.mkdir(parents=True, exist_ok=True)
    OPEN_LOG.write_text(json.dumps(log, indent=1))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dirs", nargs="+", required=True, help="tag=folder")
    p.add_argument("--top", type=int, default=30)
    args = p.parse_args()
    data = load([d.split("=", 1) for d in args.dirs])
    t = table(data, "val")
    mean = t.groupby("arm").mean(numeric_only=True).drop(columns="split").sort_values("five", ascending=False)
    print(mean.head(args.top).round(2).to_string())


if __name__ == "__main__":
    main()
