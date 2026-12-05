"""Choose one UNI2-h and one UNI2-h + CONCH variant by validation. Report their test scores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def score(y, pm, ps):
    d = np.where(pm >= .5, ps.argmax(1) + 1, 0)
    out = {"five": 100 * (d == y).mean(), "binary": 100 * ((d > 0) == (y > 0)).mean(),
           "mal_subtype_recall": 100 * (d[y > 0] == y[y > 0]).mean(),
           "macro_f1": f1_score(y, d, average="macro", labels=range(5), zero_division=0),
           "always_ductal": 100 * (np.where(pm >= .5, 1, 0) == y).mean()}
    for c, n in enumerate(("benign", "DC", "LC", "MC", "PC")):
        out["recall_" + n] = 100 * (d[y == c] == c).mean()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    records = []
    for split in range(10):
        with np.load(args.results / f"lang-{split}.npz") as z:
            n = int(z["n_val"])
            if set(z["patient"][:n]) & set(z["patient"][n:]):
                raise ValueError("Patient on both validation and test")
            for arm in [k[:-4] for k in z.files if k.endswith("__pm")]:
                for role, part in (("val", slice(None, n)), ("test", slice(n, None))):
                    records.append({"arm": arm, "split": split, "role": role,
                                    **score(z["y5"][part], z[arm + "__pm"][part], z[arm + "__ps"][part])})
    table = pd.DataFrame(records)
    mean = table.groupby(["role", "arm"]).mean(numeric_only=True).drop(columns="split")
    chosen = {}
    for label, test in (("UNI2-h", lambda a: a.startswith("uni")), ("UNI2-h + CONCH", lambda a: a.startswith(("joint", "concat", "sslvl")))):
        arms = [a for a in mean.loc["val"].index if test(a)]
        chosen[label] = mean.loc["val"].loc[arms, "five"].idxmax()
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "by-split.csv", index=False)
    mean.reset_index().to_csv(args.output / "means.csv", index=False)
    print("chosen by validation:", chosen)
    show = list(chosen.values()) + ["lang_resnet_xgb", "uni_xgb", "joint_xgb", "uni_svm", "joint_svm"]
    for role in ("val", "test"):
        print(role)
        print(mean.loc[role].loc[show].round(3).to_string())
    joined = mean.five.unstack(0).join(mean.binary.unstack(0), lsuffix="_five", rsuffix="_bin")
    print(joined.sort_values("val_five", ascending=False).round(2).to_string())
    spread = table[table.role == "test"].groupby("arm").five.std(ddof=1)
    print("test five SD:", {k: round(spread[v], 2) for k, v in chosen.items()})


if __name__ == "__main__":
    main()
