"""Decode every BreakHis photo once into a uint8 (7909, 460, 700, 3) array in canonical manifest order."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from magset.r1_adapt import FIELD, to_field
from scripts.run_breakhis_image_hybrid import MANIFEST_SHA256, file_hash


def read(path):
    with Image.open(path) as image:
        return to_field(image)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "raw-root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if file_hash(args.manifest) != MANIFEST_SHA256:
        raise ValueError("Manifest differs from the registered inventory")
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    partial = args.out.with_suffix(".partial.npy")
    array = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=(len(rows), *FIELD, 3))
    with ProcessPoolExecutor(args.workers) as pool:
        for index, field in enumerate(pool.map(read, [args.raw_root / r for r in rows.relative_path], chunksize=32)):
            array[index] = field
    array.flush()
    del array
    partial.rename(args.out)
    print("done", len(rows), args.out)


if __name__ == "__main__":
    main()
