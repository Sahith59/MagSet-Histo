"""Cache frozen UNI2-h / CONCH vectors and pooled patch tokens for one image version (0 is clean)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from magset.native_fields import CONCH_SHA256, FieldReaders, digest
from scripts.run_breakhis_image_hybrid import MANIFEST_SHA256

RGB_TO_HED = np.linalg.inv(np.array([[.65, .70, .29], [.07, .99, .11], [.27, .57, .78]]))


def stain_jitter(image, rng):
    density = -np.log((np.asarray(image, dtype=np.float32) + 1) / 256)
    hed = density @ RGB_TO_HED
    hed = hed * rng.uniform(.85, 1.15, 3) + rng.uniform(-.03, .03, 3)
    rgb = 256 * np.exp(-(hed @ np.linalg.inv(RGB_TO_HED))) - 1
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))


def make_version(image, version, index):
    if version == 0:
        return image
    rng = np.random.default_rng([812, version, index])
    image = stain_jitter(image, rng)
    for operation in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
        if rng.random() < .5:
            image = image.transpose(operation)
    return image


def lang_views(image, version, index):
    """Lang's 256 squash, random rotation and flip, and center crop, for a 224 and a 448 reader."""
    rng = np.random.default_rng([2021, version, index])
    angle, flip = (rng.uniform(-90, 90), rng.random() < .5) if version else (0., False)
    out = []
    for side, crop in ((256, 224), (512, 448)):
        view = image.resize((side, side), Image.Resampling.BILINEAR)
        if version:
            view = view.rotate(angle, Image.Resampling.BILINEAR)
        if flip:
            view = view.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        edge = (side - crop) // 2
        out.append(view.crop((edge, edge, edge + crop, edge + crop)))
    return out


class Photos(Dataset):
    def __init__(self, paths, version, transforms, lang=False):
        self.paths, self.version, self.transforms, self.lang = paths, version, transforms, lang

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")
        if self.lang:
            views = lang_views(image, self.version, index)
            return tuple(T.Compose(f.transforms[-2:])(v) for f, v in zip(self.transforms, views))
        image = make_version(image, self.version, index)
        return tuple(f(image) for f in self.transforms)


def pool(tokens, height, width, size):
    grid = tokens.float().transpose(1, 2).reshape(len(tokens), -1, height, width)
    return torch.nn.functional.avg_pool2d(grid, size).permute(0, 2, 3, 1).half().cpu().numpy()


@torch.inference_mode()
def encode(readers, loader, grid, resnet=None):
    uni, conch = readers.models["uni"], readers.models["conch"]
    out = {k: [] for k in ("uni_vec", "uni_tok", "conch_vec", "conch_text", "conch_tok")}
    if resnet is not None:
        out["resnet"] = []
    for wide, native in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            u = uni.forward_features(wide.cuda(non_blocking=True))
            native = native.cuda(non_blocking=True)
            c = conch.visual.trunk(native)
            vec = conch.encode_image(native, normalize=False, proj_contrast=False)
            text = conch.encode_image(native, normalize=True, proj_contrast=True)
        if resnet is not None:
            out["resnet"].append(resnet(wide.cuda()).float().cpu().numpy())
        out["uni_vec"].append(u[:, 0].float().cpu().numpy())
        out["uni_tok"].append(pool(u[:, 9:], *grid, 2))
        out["conch_vec"].append(vec.float().cpu().numpy())
        out["conch_text"].append(text.float().cpu().numpy())
        out["conch_tok"].append(pool(c[:, 1:], 28, 28, 4))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "raw-root", "uni-weights", "conch-weights", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--preprocess", choices=("field", "lang"), default="field")
    p.add_argument("--version", type=int, choices=range(5), required=True)
    args = p.parse_args()
    if digest(args.manifest) != MANIFEST_SHA256:
        raise ValueError("Manifest differs from the registered inventory")
    rows = pd.read_csv(args.manifest).sort_values("relative_path", ignore_index=True)
    readers = FieldReaders(args.uni_weights, args.conch_weights)
    wide = T.Compose([T.Resize((224, 341), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
                      T.CenterCrop((224, 336)), T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225))])
    data = Photos([args.raw_root / r for r in rows.relative_path], args.version, (wide, readers.transforms[1]), args.preprocess == "lang")
    resnet = None
    if args.preprocess == "lang":
        import torchvision
        resnet = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        resnet.fc = torch.nn.Identity()
        resnet = resnet.eval().cuda()
    grid = (16, 16) if args.preprocess == "lang" else (16, 24)
    arrays = encode(readers, DataLoader(data, batch_size=32, num_workers=6, pin_memory=True), grid, resnet)
    shapes = {k: v.shape[1:] for k, v in arrays.items()}
    expected = {"uni_vec": (1536,), "uni_tok": (8, grid[1] // 2, 1536), "conch_vec": (512,), "conch_text": (512,), "conch_tok": (7, 7, 768)}
    if resnet is not None:
        expected["resnet"] = (2048,)
    if shapes != expected or any(len(v) != 7909 or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError(f"Extraction check failed: {shapes}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in arrays.items():
        np.save(args.out / f"v{args.version}-{name}.npy", value)
    print("done", args.version, shapes, CONCH_SHA256[:8], torch.cuda.get_device_name(0), flush=True)


if __name__ == "__main__":
    main()
