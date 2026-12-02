"""R2: CONCH text prototypes for the eight BreakHis subtypes and zero-shot similarities for cached photo embeddings.

The prompts are fixed pathology names and textbook morphology, written before looking at any photo.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from magset.native_fields import CONCH_SHA256, digest

EIGHT = ("A", "F", "PT", "TA", "DC", "LC", "MC", "PC")
NAMES = {
    "A": ["adenosis", "adenosis of the breast", "sclerosing adenosis"],
    "F": ["fibroadenoma", "fibroadenoma of the breast"],
    "PT": ["phyllodes tumor", "benign phyllodes tumor of the breast"],
    "TA": ["tubular adenoma", "tubular adenoma of the breast"],
    "DC": ["invasive ductal carcinoma", "invasive ductal carcinoma of the breast",
           "invasive breast carcinoma of no special type"],
    "LC": ["invasive lobular carcinoma", "invasive lobular carcinoma of the breast", "lobular carcinoma"],
    "MC": ["mucinous carcinoma", "mucinous carcinoma of the breast", "colloid carcinoma of the breast"],
    "PC": ["papillary carcinoma", "papillary carcinoma of the breast", "invasive papillary carcinoma"],
}
MORPHOLOGY = {
    "A": ["adenosis with a proliferation of small glands and acini with a preserved myoepithelial layer"],
    "F": ["fibroadenoma with proliferating stroma compressing benign ducts into slit-like spaces"],
    "PT": ["phyllodes tumor with leaf-like projections of hypercellular stroma lined by epithelium"],
    "TA": ["tubular adenoma composed of tightly packed uniform small tubules with scant stroma"],
    "DC": ["invasive ductal carcinoma with nests, cords and glands of pleomorphic tumor cells in desmoplastic stroma"],
    "LC": ["invasive lobular carcinoma with small discohesive tumor cells infiltrating the stroma in single-file cords"],
    "MC": ["mucinous carcinoma with clusters of tumor cells floating in pools of extracellular mucin"],
    "PC": ["papillary carcinoma with papillae with fibrovascular cores lined by neoplastic epithelial cells"],
}
TEMPLATES = ["CLASSNAME.", "a photomicrograph showing CLASSNAME.", "a photomicrograph of CLASSNAME.",
             "an image of CLASSNAME.", "an image showing CLASSNAME.", "an example of CLASSNAME.",
             "CLASSNAME is shown.", "this is CLASSNAME.", "there is CLASSNAME.",
             "a histopathological image showing CLASSNAME.", "a histopathological image of CLASSNAME.",
             "a histopathological photograph of CLASSNAME.", "a histopathological photograph showing CLASSNAME.",
             "shows CLASSNAME.", "presence of CLASSNAME.", "CLASSNAME is present.",
             "an H&E stained image of CLASSNAME.", "an H&E stained image showing CLASSNAME.",
             "an H&E image showing CLASSNAME.", "an H&E image of CLASSNAME.", "CLASSNAME, H&E stain.", "CLASSNAME, H&E."]


@torch.inference_mode()
def prototypes(model, tokenizer, phrases):
    from conch.open_clip_custom import tokenize
    out = []
    for code in EIGHT:
        texts = [t.replace("CLASSNAME", p) for p in phrases[code] for t in TEMPLATES]
        emb = model.encode_text(tokenize(texts=texts, tokenizer=tokenizer))
        out.append(torch.nn.functional.normalize(emb.float().mean(0), dim=0))
    return torch.stack(out).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--conch-weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sources", nargs="*", default=[], help="tag=path-pattern with {v}; arrays (N,512) or (N,T,2,512)")
    args = p.parse_args()
    if digest(args.conch_weights) != CONCH_SHA256:
        raise ValueError("Unexpected CONCH weights")
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer
    model, _ = create_model_from_pretrained("conch_ViT-B-16", str(args.conch_weights), device="cpu")
    model.eval()
    tokenizer = get_tokenizer()
    protos = {"names": prototypes(model, tokenizer, NAMES), "morph": prototypes(model, tokenizer, MORPHOLOGY)}
    protos["both"] = protos["names"] + protos["morph"]
    protos["both"] /= np.linalg.norm(protos["both"], axis=1, keepdims=True)
    out = {f"proto_{k}": v for k, v in protos.items()}
    out["scale"] = np.float32(model.logit_scale.exp().item())
    for source in args.sources:
        tag, pattern = source.split("=", 1)
        arrays = [np.load(pattern.format(v=v), mmap_mode="r") for v in range(5)]
        emb = np.stack([a[..., 1, :] if a.ndim == 4 else a for a in arrays]).astype(np.float32)
        for k, proto in protos.items():
            out[f"{tag}_{k}"] = (emb @ proto.T).astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print({k: v.shape for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
