"""Extract center-field BRFound patch teacher embeddings from a pinned local checkpoint.

The upstream patch inference example describes ViT-B/16 and normalized CLS output.
The released weight file stores blocks in four chunks. Remove that storage-only
index before a strict load into timm's equivalent, unchunked vision transformer.
"""
import argparse
import csv
import hashlib
import io
import json
import platform
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
import PIL
import timm
from timm.models.vision_transformer import VisionTransformer
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import transforms


SOURCE_REV = '5bf17d614f05d1f9416ed511e6c1e1b69c989f83'
WEIGHT_REV = '93d443895f5a4d2182f2da17c740cdda934fdf1e'
WEIGHT_SHA = 'bb679675171cb85313704d55cd9f1de7c98f5f789328781f37b9078e6d6e7962'
WEIGHT_BYTES = 368936006
SOURCE_URL = f'https://github.com/wyh196646/BRFound/tree/{SOURCE_REV}'
WEIGHT_URL = f'https://huggingface.co/Microgle/BRFound/resolve/{WEIGHT_REV}/patch_encoder.pth'
DISTILLATION_SHAPES = {
    'dino_head.mlp.0.weight': (2048, 768), 'dino_head.mlp.0.bias': (2048,),
    'dino_head.mlp.2.weight': (2048, 2048), 'dino_head.mlp.2.bias': (2048,),
    'dino_head.mlp.4.weight': (256, 2048), 'dino_head.mlp.4.bias': (256,),
    'dino_head.last_layer.weight_g': (384, 1), 'dino_head.last_layer.weight_v': (384, 256),
}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_teacher(path):
    if path.stat().st_size != WEIGHT_BYTES or sha256(path) != WEIGHT_SHA:
        raise ValueError('BRFound checkpoint size or SHA-256 differs from the official release')
    checkpoint = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if set(checkpoint) != {'teacher'}:
        raise ValueError('Expected a single teacher state dictionary')
    model = VisionTransformer(img_size=224, patch_size=16, embed_dim=768, depth=12,
                              num_heads=12, mlp_ratio=4, qkv_bias=True, init_values=1e-5,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6), num_classes=0,
                              global_pool='token', weight_init='skip')
    # The upstream teacher owns this token even though unmasked inference does not use it.
    model.register_buffer('mask_token', torch.empty(1, 768))
    source = checkpoint['teacher']
    backbone = {}
    heads = {}
    for name, value in source.items():
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32:
            raise ValueError(f'Unexpected tensor type for {name}')
        if name in DISTILLATION_SHAPES:
            heads[name] = tuple(value.shape)
            continue
        if not name.startswith('backbone.'):
            raise ValueError(f'Unrecognized BRFound tensor {name}')
        key = name.removeprefix('backbone.')
        if key.startswith('blocks.'):
            _, chunk, block, rest = key.split('.', 3)
            if int(chunk) != int(block) // 3 or not 0 <= int(block) < 12:
                raise ValueError(f'Unexpected teacher block layout in {name}')
            key = f'blocks.{block}.{rest}'
        if key in backbone:
            raise ValueError(f'Duplicate mapped tensor {key}')
        backbone[key] = value
    expected = model.state_dict()
    if heads != DISTILLATION_SHAPES or set(backbone) != set(expected) or len(backbone) != 175:
        raise ValueError('Incomplete backbone or unexpected self-distillation head')
    for key, value in backbone.items():
        if value.shape != expected[key].shape:
            raise ValueError(f'Mismatched shape for {key}')
    model.load_state_dict(backbone, strict=True)
    return model.requires_grad_(False).eval()


def image_transform():
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


@torch.inference_mode()
def reference_check(teacher, device):
    """Check the preprocessing and 12 spaced CLS coordinates against the pinned teacher."""
    x, y = np.meshgrid(np.arange(700), np.arange(460))
    rgb = np.stack([(x + 2*y) % 256, (3*x + y) % 256, (x//9 + y//6) % 256], axis=-1)
    probe = image_transform()(Image.fromarray(rgb.astype(np.uint8)))
    # Calculated with the official model builder and the actual four teacher chunks.
    expected = np.array([1.23363388, 3.02421331, -1.97759831, -1.51238632,
                         0.71942180, 0.29123890, 3.40950251, -0.52013469,
                         -2.75523067, 2.95931792, 2.09490013, -0.57056266])
    observed = teacher(probe.unsqueeze(0).to(device)).cpu().numpy()[0, ::64]
    np.testing.assert_allclose(observed, expected, atol=0.001, rtol=0)
    return float(np.max(np.abs(observed - expected)))


class VerifiedFields(Dataset):
    def __init__(self, manifest, root):
        with manifest.open(newline='') as stream:
            self.rows = sorted(csv.DictReader(stream), key=lambda row: row['relative_path'])
        paths = [Path(row['relative_path']) for row in self.rows]
        if not paths or len(set(paths)) != len(paths) or any(p.is_absolute() or '..' in p.parts for p in paths):
            raise ValueError('Manifest must contain distinct relative image paths')
        self.root = root
        self.transform = image_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        data = (self.root / row['relative_path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError(f'Raw image digest mismatch at manifest row {index}')
        with Image.open(io.BytesIO(data)) as field:
            return self.transform(field.convert('RGB'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('manifest', 'raw-root', 'weights', 'out'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    fields = VerifiedFields(args.manifest, args.raw_root)
    paths = np.array([row['relative_path'] for row in fields.rows])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    teacher = load_teacher(args.weights).to(device)
    reference_error = reference_check(teacher, device)
    loader = DataLoader(fields, batch_size=32, shuffle=False, num_workers=4,
                        pin_memory=device.type == 'cuda')
    with torch.inference_mode():
        matrix = np.concatenate([teacher(batch.to(device, non_blocking=True)).cpu().numpy() for batch in loader])
    if matrix.shape != (len(paths), 768) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
        raise ValueError('Incomplete or invalid BRFound patch descriptor matrix')
    descriptor_hash = hashlib.sha256(matrix.tobytes()).hexdigest()
    manifest_hash = sha256(args.manifest)
    metadata = {
        'model': 'BRFound patch teacher ViT-B/16', 'weights_revision': WEIGHT_REV,
        'weights_url': WEIGHT_URL, 'weights_sha256': WEIGHT_SHA, 'weights_bytes': WEIGHT_BYTES,
        'official_code_revision': SOURCE_REV, 'official_code_url': SOURCE_URL,
        'loader': 'weights_only; strict unchunked teacher; 175 backbone and 8 distillation tensors verified',
        'readout': 'final layer-normalized CLS before the self-distillation head, float32',
        'preprocessing': 'RGB, bicubic shorter side 256, center crop 224, ImageNet mean and standard deviation',
        'rows': len(paths), 'width': 768, 'manifest_sha256': manifest_hash,
        'reference_max_abs_12_coords': reference_error, 'features_sha256': descriptor_hash, 'extractor_sha256': sha256(Path(__file__)),
        'device': torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
        'versions': {'python': platform.python_version(), 'torch': str(torch.__version__),
                     'torchvision': torchvision.__version__, 'timm': timm.__version__, 'pillow': PIL.__version__},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open('wb') as stream:
            np.savez(stream, feats=matrix, paths=paths, model_sha256=WEIGHT_SHA,
                     manifest_sha256=manifest_hash, provenance=json.dumps(metadata, sort_keys=True))
        tmp.replace(args.out)
    finally:
        tmp.unlink(missing_ok=True)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
