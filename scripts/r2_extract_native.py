"""R2: cache native-resolution UNI2-h tiles, the native whole field and CONCH native tiles for one photo version."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from magset.native_fields import FieldReaders, digest
from magset.r2_tiles import (CONCH_GRID, CONCH_TILE, FIELD_POOL, IMAGENET, READOUTS, UNI_GRID, UNI_TILE,
                             conch_readouts, field_box, tile_boxes, uni_readouts)
from scripts.cache_attention_tokens import make_version
from scripts.run_breakhis_image_hybrid import MANIFEST_SHA256


class NativeViews(Dataset):
    def __init__(self, paths, version, conch_normalize):
        self.paths, self.version = paths, version
        self.uni = T.Compose([T.ToTensor(), T.Normalize(*IMAGENET)])
        self.conch = T.Compose([T.ToTensor(), conch_normalize])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            image = make_version(source.convert("RGB"), self.version, index)
        w, h = image.size
        tiles = torch.stack([self.uni(image.crop(b)) for b in tile_boxes(w, h, UNI_TILE, UNI_GRID)])
        field = self.uni(image.crop(field_box(w, h)))
        conch = torch.stack([self.conch(image.crop(b)) for b in tile_boxes(w, h, CONCH_TILE, CONCH_GRID)])
        return tiles, field, conch


@torch.inference_mode()
def encode(readers, loader):
    uni, conch = readers.models["uni"], readers.models["conch"]
    out = {k: [] for k in ("tile_uni", "field_uni", "field_grid", "tile_conch")}
    for step, (tiles, field, conch_tiles) in enumerate(loader):
        b = len(field)
        if step % 100 == 0:
            print("batch", step, flush=True)
        with torch.autocast("cuda", dtype=torch.float16):
            t, _ = uni_readouts(uni, tiles.flatten(0, 1).cuda(non_blocking=True))
            f, grid = uni_readouts(uni, field.cuda(non_blocking=True), FIELD_POOL)
            c = conch_readouts(conch, conch_tiles.flatten(0, 1).cuda(non_blocking=True))
        out["tile_uni"].append(t.reshape(b, -1, *t.shape[1:]).half().cpu().numpy())
        out["field_uni"].append(f.half().cpu().numpy())
        out["field_grid"].append(grid.half().cpu().numpy())
        out["tile_conch"].append(c.reshape(b, -1, *c.shape[1:]).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "raw-root", "uni-weights", "conch-weights", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--version", type=int, choices=range(5), required=True)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    if digest(args.manifest) != MANIFEST_SHA256:
        raise ValueError("Manifest differs from the registered inventory")
    start = time.time()
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    paths = [args.raw_root / r for r in rows.relative_path]
    if args.limit:
        paths = paths[:args.limit]
    readers = FieldReaders(args.uni_weights, args.conch_weights)
    data = NativeViews(paths, args.version, readers.transforms[1].transforms[-1])
    arrays = encode(readers, DataLoader(data, batch_size=16, num_workers=7, pin_memory=True))
    k = len(READOUTS)
    expected = {"tile_uni": (6, k, 1536), "field_uni": (k, 1536), "field_grid": (*FIELD_POOL, 1536), "tile_conch": (2, 2, 512)}
    shapes = {name: v.shape[1:] for name, v in arrays.items()}
    if shapes != expected or any(len(v) != len(paths) or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError(f"Extraction check failed: {shapes}")
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = f"-limit{args.limit}" if args.limit else ""
    for name, value in arrays.items():
        np.save(args.out / f"v{args.version}-{name}{suffix}.npy", value)
    print("done", args.version, shapes, round(time.time() - start), "s", torch.cuda.get_device_name(0), flush=True)


if __name__ == "__main__":
    main()
