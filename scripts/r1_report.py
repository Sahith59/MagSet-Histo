"""Score R1 prediction files. `val` reads validation rows only; `final` opens test for locked arms once.

Files are <arch>-r1<recipe>-<split>.npz written by scripts/r1_train.py (validation rows first in `held`).
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from scripts.report_lang_protocol import score

FILE = re.compile(r"^(?P<tag>.+)-(?P<split>\d)\.npz$")


def load(folders):
    """split -> {"n_val", "y5", "patient", "held", arms: {arm: (pm, ps)}}; held rows must agree across files."""
    out = {}
    for folder in folders:
        for path in sorted(Path(folder).glob("*.npz")):
            match = FILE.match(path.name)
            if not match:
                continue
            split = int(match["split"])
            with np.load(path) as z:
                record = out.setdefault(split, {"n_val": int(z["n_val"]), "y5": z["y5"], "patient": z["patient"],
                                                "held": z["held"], "arms": {}})
                if int(z["n_val"]) != record["n_val"] or not np.array_equal(z["held"], record["held"]):
                    raise ValueError(f"Held rows differ in {path}")
                for arm in (k[:-4] for k in z.files if k.endswith("__pm")):
                    record["arms"][arm] = (z[arm + "__pm"], z[arm + "__ps"])
    for split, record in out.items():
        n = record["n_val"]
        if set(record["patient"][:n]) & set(record["patient"][n:]):
            raise ValueError(f"Patient on both validation and test in split {split}")
    return out


def table(data, role, arms=None):
    rows = []
    for split, record in sorted(data.items()):
        n = record["n_val"]
        part = slice(None, n) if role == "val" else slice(n, None)
        for arm, (pm, ps) in record["arms"].items():
            if arms is None or arm in arms:
                rows.append({"arm": arm, "split": split, "role": role, **score(record["y5"][part], pm[part], ps[part])})
    return pd.DataFrame(rows)


def nested(data, family):
    """Per split, the family arm with the best validation five-category accuracy (then binary, then name)."""
    val = table(data, "val")
    val = val[val.arm.str.fullmatch(family)]
    picks = {}
    for split, group in val.groupby("split"):
        best = group.sort_values(["five", "binary", "arm"], ascending=[False, False, True]).iloc[0]
        picks[int(split)] = best.arm
    rows = []
    for split, arm in picks.items():
        for role in ("val", "test"):
            scored = table({split: data[split]}, role, {arm})
            rows.append(dict(scored.iloc[0], chosen=arm))
    return pd.DataFrame(rows)


def summary(frame):
    numeric = frame.drop(columns=[c for c in ("split", "role", "arm", "chosen") if c in frame])
    out = numeric.mean().round(3).to_dict()
    out["sd_five"] = round(float(frame.five.std(ddof=1)), 3) if len(frame) > 1 else None
    out["sd_binary"] = round(float(frame.binary.std(ddof=1)), 3) if len(frame) > 1 else None
    out["splits"] = int(frame.split.nunique())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("val", "merge", "final"))
    p.add_argument("--results", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--locked", type=Path, help="JSON: {label: arm} written before test is opened")
    p.add_argument("--families", type=Path, help="JSON: {label: regex} for nested per-split selection")
    p.add_argument("--family", default=".*", help="merge: keep only arms matching this regex")
    args = p.parse_args()
    data = load(args.results)
    if args.mode == "val":
        frame = table(data, "val")
        counts = frame.groupby("arm").split.nunique()
        mean = frame.groupby("arm").mean(numeric_only=True).drop(columns="split").join(counts.rename("splits"))
        pd.set_option("display.width", 220)
        cols = ["splits", "five", "binary", "mal_subtype_recall", "macro_f1", "recall_benign", "recall_DC",
                "recall_LC", "recall_MC", "recall_PC"]
        print(mean[cols].sort_values("five", ascending=False).round(2).to_string())
        print(frame.pivot(index="arm", columns="split", values="five").round(1).to_string())
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "merge":
        for split, record in data.items():
            arrays = {"held": record["held"], "n_val": record["n_val"], "y5": record["y5"], "patient": record["patient"]}
            for arm, (pm, ps) in record["arms"].items():
                if re.fullmatch(args.family, arm):
                    arrays[arm + "__pm"], arrays[arm + "__ps"] = pm, ps
            np.savez_compressed(args.output / f"lang-{split}.npz", **arrays)
        return
    locked = json.loads(args.locked.read_text()) if args.locked else {}
    families = json.loads(args.families.read_text()) if args.families else {}
    report = {"opened_utc": datetime.now(timezone.utc).isoformat(), "locked": locked, "families": families}
    frames = []
    for label, arm in locked.items():
        for role in ("val", "test"):
            frame = table(data, role, {arm})
            if frame.split.nunique() != 10:
                raise ValueError(f"{arm} has {frame.split.nunique()} splits")
            frames.append(frame.assign(label=label))
            report.setdefault(label, {})[role] = summary(frame)
    for label, family in families.items():
        frame = nested(data, family)
        if frame.split.nunique() != 10:
            raise ValueError(f"{family} covers {frame.split.nunique()} splits")
        frames.append(frame.assign(label=label))
        for role in ("val", "test"):
            report.setdefault(label, {})[role] = summary(frame[frame.role == role])
        report[label]["chosen"] = frame[frame.role == "test"].set_index("split").chosen.to_dict()
    pd.concat(frames).to_csv(args.output / "by-split.csv", index=False)
    (args.output / "final.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
