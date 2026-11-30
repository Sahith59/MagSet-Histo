"""Cache both native encoders on one fixed overview/detail geometry per Slurm task."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


def select_view(image, view):
    w,h = image.size
    if view==0:
        edge = max(w,h)
        canvas = Image.new("RGB", (edge,edge), color=(255,255,255))
        canvas.paste(image,((edge-w)//2,(edge-h)//2))
        return canvas
    if not 1<=view<=4:
        raise ValueError("view must be between 0 and 4")
    side = min(min(w,h),(max(w,h)+1)//2)
    row,col = divmod(view-1,2)
    x,y = col*(w-side),row*(h-side)
    return image.crop((x,y,x+side,y+side))


class Views(Dataset):
    def __init__(self,paths,root,view,uni_tf,conch_tf):
        self.paths,self.root,self.view,self.uni_tf,self.conch_tf=paths,root,view,uni_tf,conch_tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self,index):
        with Image.open(self.root/self.paths[index]) as image:
            rgb = select_view(image.convert("RGB"),self.view)
            return self.uni_tf(rgb),self.conch_tf(rgb)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def main():
    from torchvision import transforms as T
    from conch.open_clip_custom import create_model_from_pretrained
    import timm

    parser=argparse.ArgumentParser()
    for arg in ("manifest","raw-root","official-conch","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--view",type=int,choices=range(5),required=True)
    args=parser.parse_args()
    if digest(args.official_conch)!="40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c":
        raise ValueError("CONCH revision mismatch")
    manifest_hash = digest(args.manifest)
    if manifest_hash!="958893f923a745220fac66f19656bcdbfb38996f70ef8044e1349619f4102e31":
        raise ValueError("Manifest differs from registered inventory")
    rows=pd.read_csv(args.manifest).sort_values("relative_path",ignore_index=True)
    paths=rows.relative_path.to_numpy(dtype=str)
    conch,conch_tf=create_model_from_pretrained("conch_ViT-B-16",str(args.official_conch),device="cuda")
    uni=timm.create_model("hf-hub:MahmoodLab/UNI2-h",pretrained=True,img_size=224,patch_size=14,
                         depth=24,num_heads=24,init_values=1e-5,embed_dim=1536,mlp_ratio=2.66667*2,
                         num_classes=0,no_embed_class=True,mlp_layer=timm.layers.SwiGLUPacked,
                         act_layer=torch.nn.SiLU,reg_tokens=8,dynamic_img_size=True).cuda().eval()
    conch.eval()
    uni_tf=T.Compose([T.Resize(224,interpolation=T.InterpolationMode.BILINEAR,antialias=True),T.CenterCrop(224),
                      T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    loader=DataLoader(Views(paths,args.raw_root,args.view,uni_tf,conch_tf),batch_size=32,num_workers=4,pin_memory=True)
    u_arrays,c_arrays=[],[]
    with torch.inference_mode():
        for u,c in loader:
            with torch.autocast("cuda",dtype=torch.float16):
                u=uni(u.cuda(non_blocking=True))
                c=conch.encode_image(c.cuda(non_blocking=True),normalize=False,proj_contrast=False)
            u_arrays.append(u.float().cpu().numpy())
            c_arrays.append(c.float().cpu().numpy())
    u,c=np.concatenate(u_arrays),np.concatenate(c_arrays)
    if u.shape!=(7909,1536) or c.shape!=(7909,512) or not np.isfinite(u).all() or not np.isfinite(c).all():
        raise ValueError("Spatial feature extraction failed shape/finiteness checks")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.out.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(stream,uni=u,conch=c,paths=paths,view=args.view,manifest_sha256=manifest_hash,
                 encoder_revision_uni="d517a8dd47902dd7c308b3c36f63bce47e7b9a43",
                 encoder_revision_conch="f9ca9f877171a28ade80228fb195ac5d79003357")
    tmp.replace(args.out)
    print("Extracted",args.view,u.shape,c.shape,torch.cuda.get_device_name(0),flush=True)


if __name__=="__main__":
    main()
