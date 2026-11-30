"""Extract the supervised CONCH visual readout and audit exact decoded image duplicates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


class MicroscopeFields(Dataset):
    def __init__(self, paths, root, transform):
        self.paths, self.root, self.transform = paths, root, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.root / self.paths[index]) as image:
            rgb = image.convert("RGB")
            digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:RGB:".encode() + rgb.tobytes()).hexdigest()
            return self.transform(rgb), digest


def main():
    parser = argparse.ArgumentParser()
    for arg in ("manifest", "raw-root", "weights", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    from conch.open_clip_custom import create_model_from_pretrained

    with args.weights.open("rb") as stream:
        model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if model_hash != "40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c":
        raise ValueError("Unexpected CONCH checkpoint")
    if not torch.cuda.is_available():
        raise RuntimeError("A scheduler GPU is required")
    model, transform = create_model_from_pretrained("conch_ViT-B-16", str(args.weights), device="cuda")
    model.eval()
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    paths = rows.relative_path.to_numpy(dtype=str)
    fields = MicroscopeFields(paths, args.raw_root, transform)
    loader = DataLoader(fields, batch_size=32, num_workers=4, pin_memory=True, shuffle=False)
    features, pixels = [], []
    with torch.inference_mode():
        for batch, digests in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                raw = model.encode_image(batch.cuda(non_blocking=True), normalize=False, proj_contrast=False)
            features.append(raw.float().cpu().numpy())
            pixels.extend(digests)
    matrix = np.concatenate(features)
    if len(matrix) != len(rows) or not np.isfinite(matrix).all():
        raise ValueError("Visual cache failed completeness or finiteness check")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, feats=matrix, paths=paths, pixels=np.array(pixels),
                 manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(), model_sha256=model_hash)
    tmp.replace(args.out)
    print(json.dumps({"rows":len(paths), "visual_width":matrix.shape[1],
                      "unique_rgb_images":len(set(pixels)), "device":torch.cuda.get_device_name(0)}))


if __name__ == "__main__":
    main()
