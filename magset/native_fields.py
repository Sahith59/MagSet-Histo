"""Pixel-to-descriptor path for the native center-field UNI2-h + CONCH experiment."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


UNI_SHA256 = "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"
CONCH_SHA256 = "40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c"


def digest(path):
    result = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


class Fields(Dataset):
    def __init__(self, paths, transforms):
        self.paths, self.transforms = paths, transforms

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            rgb = source.convert("RGB")
            return tuple(transform(rgb) for transform in self.transforms)


class FieldReaders:
    def __init__(self, uni_weights=None, conch_weights=None):
        if not torch.cuda.is_available():
            raise RuntimeError("The verified native extraction recipe requires a CUDA device")
        self.models, self.transforms = {}, []
        if uni_weights is not None:
            import timm
            from torchvision import transforms as T

            if digest(uni_weights) != UNI_SHA256:
                raise ValueError("Unexpected UNI2-h weights")
            uni = timm.create_model(
                "vit_giant_patch14_224", pretrained=False, img_size=224, patch_size=14,
                depth=24, num_heads=24, init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667*2,
                num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True, global_pool="token",
            )
            timm.models.load_checkpoint(uni, str(uni_weights), strict=True)
            self.models["uni"] = uni.eval().cuda()
            self.transforms.append(T.Compose([
                T.Resize(224, interpolation=T.InterpolationMode.BILINEAR, antialias=True),
                T.CenterCrop(224), T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225)),
            ]))
        if conch_weights is not None:
            from conch.open_clip_custom import create_model_from_pretrained

            if digest(conch_weights) != CONCH_SHA256:
                raise ValueError("Unexpected CONCH weights")
            conch, transform = create_model_from_pretrained("conch_ViT-B-16", str(conch_weights), device="cuda")
            self.models["conch"] = conch.eval()
            self.transforms.append(transform)
        if not self.models:
            raise ValueError("Provide at least one reader")

    def encode_batches(self, paths, *, batch_size=32, workers=0, batch_sampler=None):
        """Yield float32 descriptors in caller order. Use the supplied native transform for each reader."""
        dataset = Fields(paths, self.transforms)
        options = {"batch_sampler": batch_sampler} if batch_sampler is not None else {"batch_size": batch_size}
        loader = DataLoader(dataset, num_workers=workers, pin_memory=True, **options)
        with torch.inference_mode():
            for images in loader:
                batch = {}
                with torch.autocast("cuda", dtype=torch.float16):
                    for (name, model), tensor in zip(self.models.items(), images):
                        tensor = tensor.cuda(non_blocking=True)
                        if name == "uni":
                            features = model(tensor)
                        else:
                            features = model.encode_image(tensor, normalize=False, proj_contrast=False)
                        batch[name] = features.float().cpu().numpy()
                if not all(np.isfinite(features).all() for features in batch.values()):
                    raise ValueError("Non-finite image features")
                yield batch
