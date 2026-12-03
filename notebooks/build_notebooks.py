"""Write the BreakHis UNI2-h + CONCH notebook. (The UNI2-h-only notebook was retired on December 3, 2026.)"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def cells():
    name = "UNI2-h + CONCH"
    other = "UNI2-h only"
    reference = ("70.10", "92.51")
    out = []
    out.append(md(f"""
# BreakHis two-step classifier with {name}

**Task.** Give the model **one microscope photo** of breast tissue. Step 1 decides **benign or malignant**. If malignant, step 2 names the carcinoma: **ductal, lobular, mucinous or papillary**. The final answer is one of five labels.

**What this notebook does, in order**

1. Reads the BreakHis dataset and shows what the photos and labels look like.
2. Builds the patient split of Lang et al. (SPIE 2021): 70% of patients for training and 30% held out, with the held-out 30% cut into **15% validation** and **15% test** patients. Ten random shuffles.
3. Prepares each photo exactly as Lang et al. do (256 × 256 resize, rotation and flip for training, 224 × 224 center crop).
4. Describes the architecture: a frozen **{name}** reader followed by a small trainable two-step head with a global-context block.
5. Reads every photo with the frozen encoders.
6. Trains the two-step head on each split (two seeds), lets validation choose the training length, and scores test once.
7. Computes the metrics and shows confusion matrices, recall per class, accuracy per magnification and confidence.
8. Compares with the published benchmark and with the UNI2-h-only model.
9. Shows Grad-CAM heat maps on test photos, made by the research web application's own model and code, and screenshots of the application.

Every code cell below was run; its output is saved under it. To run it yourself you need the BreakHis v1 dataset, a CUDA GPU and the gated model weights (UNI2-h and CONCH) from Hugging Face. *Research use only, not for clinical diagnosis.*
"""))
    out.append(md("""
## 0. Setup

Set the paths through environment variables before starting Jupyter, or edit them here.

| Variable | Meaning |
| --- | --- |
| `BREAKHIS_ROOT` | folder `BreaKHis_v1/histology_slides/breast` from the official download |
| `UNI2_WEIGHTS` | `pytorch_model.bin` of `MahmoodLab/UNI2-h` |
| `CONCH_WEIGHTS` | `pytorch_model.bin` of `MahmoodLab/conch` |
| `ZIP_SPLITS` | optional: folder with `split_0.npz` … `split_9.npz` from the supplied SSL-VL notebook, used only to double-check the splits |
| `APP_SCREENSHOTS` | optional: folder with screenshots of the web application |
| `APP_BUNDLE` | the web application's model folder (private, default `.local/bundles/uni2h-conch-lang`), used by the Grad-CAM section |
| `REPO_ROOT` | the repository root (default: the folder above `notebooks/`), so the Grad-CAM section can import the application's code |

Packages: `torch`, `torchvision`, `timm 1.0`, `scikit-learn`, `pandas`, `matplotlib`, `xgboost` and, for CONCH, the authors' `conch` package (`pip install git+https://github.com/mahmoodlab/CONCH`).
"""))
    out.append(code(f"""
import hashlib, math, os, time, warnings
os.environ.setdefault("TQDM_DISABLE", "1")
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

warnings.filterwarnings("ignore")      # hide library deprecation and device notices
pd.set_option("display.width", 160)
plt.rcParams.update({{"figure.dpi": 110, "font.size": 9}})

HYBRID = True                       # False: UNI2-h only. True: UNI2-h + CONCH.
BREAKHIS_ROOT = Path(os.environ.get("BREAKHIS_ROOT", "BreaKHis_v1/histology_slides/breast"))
UNI2_WEIGHTS = Path(os.environ.get("UNI2_WEIGHTS", "weights/uni2-h/pytorch_model.bin"))
CONCH_WEIGHTS = Path(os.environ.get("CONCH_WEIGHTS", "weights/conch/pytorch_model.bin"))
ZIP_SPLITS = os.environ.get("ZIP_SPLITS")
APP_SCREENSHOTS = os.environ.get("APP_SCREENSHOTS")
QUICK = os.environ.get("QUICK") == "1"   # a fast technical check, not a result

SPLITS = [0] if QUICK else list(range(10))
SEEDS = (812,) if QUICK else (812, 813)
EPOCHS = (5,) if QUICK else (5, 10, 20, 30)   # checkpoints; validation picks one per split
VERSIONS = 5            # version 0 = clean photo, versions 1-4 = augmented copies for training
BATCH, LR, WEIGHT_DECAY, MIXUP_ALPHA = 256, 3e-4, 0.05, 0.4
DEVICE = "cuda"

assert torch.cuda.is_available(), "A CUDA GPU is required to read the photos with the frozen encoders."
print("PyTorch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
print("Dataset folder found:", BREAKHIS_ROOT.is_dir())
"""))
    out.append(md("""
## 1. The dataset

BreakHis v1 has 7,909 RGB photos (700 × 460 pixels) taken from 82 patients at four microscope magnifications: **40×, 100×, 200× and 400×**. Each filename carries the label, the patient and the magnification, for example `SOB_M_DC-14-11031-40-001.png` is malignant (M), ductal carcinoma (DC), patient 14-11031, 40×, photo 1.

The four benign tumour types are pooled into one **benign** label. The four carcinomas keep their own labels. Photos of **all four magnifications are mixed together**; the model is not told which magnification a photo has.
"""))
    out.append(code("""
rows = []
for path in sorted(BREAKHIS_ROOT.rglob("*.png")):
    if not path.name.startswith("SOB_"):
        continue
    head, year, pid, magnification, sequence = path.stem.split("-")
    _, broad, subtype = head.split("_")
    rows.append(dict(path=str(path), subtype=subtype, patient=f"{year}-{pid}",
                     magnification=int(magnification), broad="malignant" if broad == "M" else "benign"))
df = pd.DataFrame(rows).sort_values("path", ignore_index=True)

EIGHT = ["A", "F", "PT", "TA", "DC", "LC", "MC", "PC"]
FIVE = ["benign", "ductal", "lobular", "mucinous", "papillary"]
TO_FIVE = {"A": 0, "F": 0, "PT": 0, "TA": 0, "DC": 1, "LC": 2, "MC": 3, "PC": 4}
df["y5"] = df.subtype.map(TO_FIVE)
y5 = df.y5.to_numpy()
patients = df.patient.to_numpy()
subtypes = df.subtype.to_numpy()

table = pd.crosstab(df.subtype, df.magnification).reindex(EIGHT)
table["all"] = table.sum(1)
table.insert(0, "patients", df.groupby("subtype").patient.nunique().reindex(EIGHT))
table["final label"] = [FIVE[TO_FIVE[s]] for s in table.index]
table.loc["total"] = list(table.drop(columns="final label").sum()) + [""]
table.loc["total", "patients"] = df.patient.nunique()
print(f"{len(df)} photos, {df.patient.nunique()} patient IDs")
table
"""))
    out.append(code("""
names = {"A": "adenosis", "F": "fibroadenoma", "PT": "phyllodes tumour", "TA": "tubular adenoma",
         "DC": "ductal carcinoma", "LC": "lobular carcinoma", "MC": "mucinous carcinoma", "PC": "papillary carcinoma"}
show = ["F", "DC", "LC", "MC", "PC"]
fig, axes = plt.subplots(len(show), 4, figsize=(10, 2.0 * len(show)))
for i, sub in enumerate(show):
    patient = sorted(df[df.subtype == sub].patient.unique())[0]
    for j, mag in enumerate((40, 100, 200, 400)):
        photo = df[(df.patient == patient) & (df.magnification == mag)].path.iloc[0]
        axes[i, j].imshow(Image.open(photo))
        axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        if i == 0:
            axes[i, j].set_title(f"{mag}×")
    axes[i, 0].set_ylabel(f"{names[sub]}\\n→ {FIVE[TO_FIVE[sub]]}", fontsize=8)
fig.suptitle("One patient per class at the four magnifications (each photo is classified on its own)")
plt.tight_layout(); plt.show()
"""))
    out.append(md("""
## 2. Training, validation and test patients (Lang et al. protocol)

Lang et al. (Table 4) hold out **10 ductal, 2 lobular, 2 mucinous and 2 papillary patients** per shuffle, plus about 30% of the benign patients (1 adenosis, 3 fibroadenoma, 1 phyllodes, 2 tubular adenoma). Everything else trains. No patient is ever on two sides. The paper publishes the counts, not the patient lists, so the ten shuffles below are generated with fixed seeds (the same code as the supplied SSL-VL notebook).

The held-out 30% (23 patients) is then cut **by patient** into:
- **validation** (5 ductal, 1 lobular, 1 mucinous, 1 papillary, 3 benign): used only to choose the training length;
- **test** (5 ductal, 1 lobular, 1 mucinous, 1 papillary, 4 benign): scored once at the end.

One patient ID appears under two labels (ductal and lobular); it is always kept on one side and assigned to the rarer type, as in Lang's table.
"""))
    out.append(code("""
TEST_N = {"DC": 10, "LC": 2, "MC": 2, "PC": 2, "A": 1, "F": 3, "PT": 1, "TA": 2}
patients_per_type = df.groupby("subtype").patient.nunique()
PRIMARY = df.groupby("patient").subtype.unique().apply(lambda s: min(s, key=lambda t: patients_per_type[t]))

def lang_split(r):
    rng = np.random.RandomState(r)
    held = set()
    for sub in sorted(TEST_N):
        pool = sorted(PRIMARY[PRIMARY == sub].index)
        rng.shuffle(pool)
        held.update(pool[:TEST_N[sub]])
    return np.flatnonzero(~np.isin(patients, list(held))), np.flatnonzero(np.isin(patients, list(held)))

def cut_validation_test(held, r):
    rng = np.random.RandomState(20_000 + r)
    rarity = {s: len(set(patients[subtypes == s])) for s in EIGHT}
    primary = {p: min(set(subtypes[patients == p]), key=lambda s: rarity[s]) for p in sorted(set(patients[held]))}
    validation = set()
    for kinds, take in ((EIGHT[:4], 3), (("DC",), 5), (("LC",), 1), (("MC",), 1), (("PC",), 1)):
        pool = sorted(p for p, s in primary.items() if s in kinds)
        rng.shuffle(pool)
        validation.update(pool[:take])
    in_val = np.isin(patients[held], list(validation))
    return held[in_val], held[~in_val]

ROLES = {}
for r in range(10):
    fit, held = lang_split(r)
    val, test = cut_validation_test(held, r)
    sides = [set(patients[s]) for s in (fit, val, test)]
    assert not (sides[0] & sides[1] or sides[0] & sides[2] or sides[1] & sides[2]), "patient on two sides"
    ROLES[r] = dict(fit=fit, val=val, test=test)
    if ZIP_SPLITS:
        with np.load(Path(ZIP_SPLITS) / f"split_{r}.npz", allow_pickle=True) as z:
            assert np.array_equal(np.sort(z["test_idx"]), held), f"split {r} differs from the supplied notebook"
if ZIP_SPLITS:
    print("All ten held-out sets are identical to the supplied SSL-VL notebook's splits.")

summary = []
for r, s in ROLES.items():
    entry = {"split": r}
    for role in ("fit", "val", "test"):
        entry[f"{role} patients"] = len(set(patients[s[role]]))
        entry[f"{role} photos"] = len(s[role])
    summary.append(entry)
print("Patients and photos per role ('fit' = training):")
pd.DataFrame(summary).set_index("split")
"""))
    out.append(code("""
r0 = ROLES[0]
def per_class(ix):
    # Each patient is counted once, under the type the split assigns it (the shared ID counts as lobular).
    return pd.Series([sum(TO_FIVE[PRIMARY[p]] == c for p in set(patients[ix])) for c in range(5)], index=FIVE)
print("Split 0: patients per final class")
display(pd.DataFrame({role: per_class(r0[role]) for role in ("fit", "val", "test")}).T)
print("Split 0: photos per magnification (all four magnifications appear in every role)")
display(pd.DataFrame({role: df.magnification.iloc[r0[role]].value_counts().sort_index() for role in ("fit", "val", "test")}).T)
"""))
    out.append(md("""
## 3. How a photo is prepared (Lang et al. preprocessing)

- **Training:** resize the 700 × 460 photo to 256 × 256, rotate by a random angle in [−90°, 90°], flip horizontally at random, cut the central 224 × 224, normalise with the ImageNet mean and standard deviation. We pre-compute four such random copies of every training photo (versions 1–4).
- **Validation and test:** the clean photo only (version 0): resize to 256 × 256, central 224 × 224, normalise. No flips, no averaging.
- **CONCH** reads 448 × 448 pixels, so it gets the same steps at twice the size (512 × 512, central 448 × 448) with CONCH's own normalisation.

The model therefore sees the central 87.5% of the photo's width and height.
"""))
    out.append(code("""
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CONCH_NORM = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))

def lang_views(image, version, index):
    \"\"\"Version 0 is the clean test-time view. Versions 1-4 add Lang's rotation and flip.\"\"\"
    rng = np.random.default_rng([2021, version, index])
    angle, flip = (rng.uniform(-90, 90), rng.random() < 0.5) if version else (0.0, False)
    views = []
    for side, crop in ((256, 224), (512, 448)):
        view = image.resize((side, side), Image.Resampling.BILINEAR)
        if version:
            view = view.rotate(angle, Image.Resampling.BILINEAR)
        if flip:
            view = view.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        edge = (side - crop) // 2
        views.append(view.crop((edge, edge, edge + crop, edge + crop)))
    return views          # [224 x 224 view for UNI2-h, 448 x 448 view for CONCH]

example = Image.open(df[df.subtype == "DC"].path.iloc[0]).convert("RGB")
fig, axes = plt.subplots(1, 6, figsize=(13, 2.6))
axes[0].imshow(example); axes[0].set_title(f"original {example.size[0]}×{example.size[1]}")
axes[1].imshow(example.resize((256, 256))); axes[1].set_title("resized 256×256")
for k in range(4):
    axes[2 + k].imshow(lang_views(example, k, 0)[0])
    axes[2 + k].set_title("clean 224×224 (test)" if k == 0 else f"training copy {k}")
for a in axes:
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()
"""))
    out.append(md("""
## 4. Architecture

```
one RGB photo (any magnification)
   └─ Lang preprocessing → 224 × 224 (UNI2-h) and 448 × 448 (CONCH)
        ├─ UNI2-h  (ViT-H/14, 24 blocks, frozen)  → CLS vector 1,536 + 16 × 16 patch tokens → 8 × 8 grid
        └─ CONCH   (ViT-B/16, frozen)             → image vector 512 + 28 × 28 patch tokens → 7 × 7 grid
   trainable head
        each vector → LayerNorm → Linear → 256
        each grid   → LayerNorm → Linear → 256 → global-context block → average → 256
        concatenate (1,024) → GELU → dropout 0.4
        ├─ step 1: Linear → 2 scores → P(malignant)
        └─ step 2: Linear → 4 scores → P(ductal, lobular, mucinous, papillary | malignant)
decision: P(malignant) < 0.5 → benign; otherwise the carcinoma with the highest step-2 probability
```

- **Frozen readers.** UNI2-h was pre-trained by its authors on over 200 million pathology image tiles, CONCH on 1.17 million pathology image–caption pairs. Their weights never change here; only the small head below learns from BreakHis.
- **Global-context block** (from the supplied `global-context-gating-breakhis` notebook): a 1 × 1 convolution scores every grid position, a softmax turns the scores into weights, the weighted sum gives one context vector, a two-layer bottleneck transforms it, and the result is added back to every position. Non-local attention and the spatial-sequence gate from the other two supplied notebooks were also tested; each changed accuracy by less than one point.
- **Two steps, one head.** Step 1 learns from all training photos; step 2 learns only from malignant training photos. Both losses weight a photo by 1/√(photos of its class × photos of its patient), so large classes and patients with many photos do not dominate.
- **Mixup.** During training, pairs of photos are blended in the head's feature space with a Beta(0.4, 0.4) weight and their losses are blended the same way. This was the change that helped most in our study.
"""))
    out.append(code("""
class GlobalContext(nn.Module):
    \"\"\"Global-context block: one softmax-weighted context vector, transformed and added to every position.\"\"\"
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.score = nn.Conv2d(channels, 1, 1, bias=False)
        self.down = nn.Conv2d(channels, channels // reduction, 1, bias=False)
        self.up = nn.Conv2d(channels // reduction, channels, 1, bias=False)
        for layer in (self.score, self.down, self.up):
            nn.init.kaiming_normal_(layer.weight)

    def forward(self, x):                                   # x: [batch, channels, h, w]
        weight = torch.softmax(self.score(x).flatten(2), dim=-1)
        context = (x.flatten(2) * weight).sum(-1)[:, :, None, None]
        return x + self.up(F.relu(self.down(context)))

class GridBranch(nn.Module):
    def __init__(self, width, channels=256):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))
        self.block = GlobalContext(channels)

    def forward(self, tokens):                              # tokens: [batch, h, w, width]
        return self.block(self.project(tokens).permute(0, 3, 1, 2)).mean((2, 3))

class TwoStepHead(nn.Module):
    \"\"\"Returns step-1 logits [batch, 2] and step-2 logits [batch, 4].\"\"\"
    def __init__(self, inputs, channels=256, dropout=0.4):
        super().__init__()
        self.names = [name for name, _, _ in inputs]
        self.branches = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels)) if kind == "vector" else GridBranch(width, channels)
            for _, kind, width in inputs)
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Linear(channels * len(inputs), 2)
        self.subtype = nn.Linear(channels * len(inputs), 4)

    def embed(self, batch):
        return self.drop(F.gelu(torch.cat([b(batch[n]) for n, b in zip(self.names, self.branches)], 1)))

    def forward(self, batch):
        x = self.embed(batch)
        return self.gate(x), self.subtype(x)

INPUTS = [("uni_vec", "vector", 1536), ("uni_tok", "grid", 1536)]
if HYBRID:
    INPUTS += [("conch_vec", "vector", 512), ("conch_tok", "grid", 768)]
head = TwoStepHead(INPUTS)
print(head)
print(f"Trainable parameters in the head: {sum(p.numel() for p in head.parameters()):,}")
"""))
    out.append(code("""
fig, ax = plt.subplots(figsize=(11, 3.2)); ax.axis("off")
def box(x, y, w, h, text, shade="white"):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=shade, edgecolor="black", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)
def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.1))
box(0.0, 1.2, 1.4, 0.9, "one photo\\n40-400×")
box(1.8, 1.2, 1.6, 0.9, "Lang preprocessing\\n224×224" + ("\\n(448 for CONCH)" if HYBRID else ""))
if HYBRID:
    box(3.8, 1.85, 1.9, 0.75, "UNI2-h (frozen)\\nCLS + 8×8 tokens", "#eeeeee")
    box(3.8, 0.75, 1.9, 0.75, "CONCH (frozen)\\nvector + 7×7 tokens", "#eeeeee")
    arrow(3.4, 1.65, 3.8, 2.2); arrow(3.4, 1.65, 3.8, 1.12); arrow(5.7, 2.2, 6.1, 1.8); arrow(5.7, 1.12, 6.1, 1.5)
else:
    box(3.8, 1.2, 1.9, 0.9, "UNI2-h (frozen)\\nCLS + 8×8 tokens", "#eeeeee")
    arrow(3.4, 1.65, 3.8, 1.65); arrow(5.7, 1.65, 6.1, 1.65)
box(6.1, 1.2, 2.0, 0.9, "head: projections +\\nglobal-context block")
box(8.5, 2.05, 1.9, 0.7, "step 1: benign /\\nmalignant")
box(8.5, 0.55, 1.9, 0.7, "step 2: ductal, lobular,\\nmucinous, papillary")
arrow(1.4, 1.65, 1.8, 1.65); arrow(8.1, 1.65, 8.5, 2.4); arrow(9.45, 2.05, 9.45, 1.25)
ax.text(9.6, 1.62, "only if malignant", fontsize=7.5, style="italic")
ax.set_xlim(-0.1, 10.6); ax.set_ylim(0.3, 3.0)
ax.set_title("Two-step architecture (" + ("UNI2-h + CONCH" if HYBRID else "UNI2-h") + ")", fontsize=10)
plt.show()
"""))
    out.append(md(f"""
## 5. Read every photo with the frozen encoders

Each photo is read five times: the clean view (version 0, used for validation and test) and four random Lang-style training copies (versions 1–4). The encoders are frozen, so this is done once and kept in GPU memory.
- UNI2-h: the CLS vector (1,536 numbers) and its 16 × 16 patch tokens, averaged 2 × 2 into an 8 × 8 grid.
- CONCH: the 512-number image vector before its text projection, and its 28 × 28 patch tokens averaged 4 × 4 into a 7 × 7 grid.

We also hash the decoded pixels of every photo. A few BreakHis files contain identical pictures; photos with identical pixels are grouped with the same patient for the loss weights.
"""))
    out.append(code("""
import timm
from torchvision import transforms as T
from torch.utils.data import DataLoader, Dataset

uni = timm.create_model("vit_giant_patch14_224", pretrained=False, img_size=224, patch_size=14, depth=24,
                        num_heads=24, init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0,
                        no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
                        reg_tokens=8, dynamic_img_size=True)
timm.models.load_checkpoint(uni, str(UNI2_WEIGHTS), strict=True)
uni = uni.eval().to(DEVICE)
print(f"UNI2-h loaded: {sum(p.numel() for p in uni.parameters()) / 1e6:.0f} million frozen parameters")
if HYBRID:
    from conch.open_clip_custom import create_model_from_pretrained
    conch, _ = create_model_from_pretrained("conch_ViT-B-16", str(CONCH_WEIGHTS), device=DEVICE)
    conch = conch.eval()
    print(f"CONCH loaded: {sum(p.numel() for p in conch.parameters()) / 1e6:.0f} million frozen parameters")

to_uni = T.Compose([T.ToTensor(), T.Normalize(*IMAGENET)])
to_conch = T.Compose([T.ToTensor(), T.Normalize(*CONCH_NORM)])

class Photos(Dataset):
    def __init__(self, version):
        self.version = version

    def __len__(self):
        return len(df)

    def __getitem__(self, i):
        with Image.open(df.path[i]) as source:
            rgb = source.convert("RGB")
        digest = hashlib.sha256(np.asarray(rgb).tobytes()).hexdigest() if self.version == 0 else ""
        small, large = lang_views(rgb, self.version, i)
        return to_uni(small), (to_conch(large) if HYBRID else torch.zeros(1)), digest

def pool(tokens, side, size):
    grid = tokens.float().transpose(1, 2).reshape(len(tokens), -1, side, side)
    return F.avg_pool2d(grid, size).permute(0, 2, 3, 1).half()

FEATURES = {k: [] for k in ["uni_vec", "uni_tok"] + (["conch_vec", "conch_tok"] if HYBRID else [])}
pixel_hash = []
for version in range(VERSIONS):
    start, parts = time.time(), {k: [] for k in FEATURES}
    loader = DataLoader(Photos(version), batch_size=32, num_workers=6, pin_memory=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for small, large, digest in loader:
            u = uni.forward_features(small.to(DEVICE, non_blocking=True))
            parts["uni_vec"].append(u[:, 0].half())
            parts["uni_tok"].append(pool(u[:, 9:], 16, 2))     # 8 register tokens follow the CLS token
            if HYBRID:
                large = large.to(DEVICE, non_blocking=True)
                parts["conch_vec"].append(conch.encode_image(large, normalize=False, proj_contrast=False).half())
                parts["conch_tok"].append(pool(conch.visual.trunk(large)[:, 1:], 28, 4))
            if version == 0:
                pixel_hash.extend(digest)
    for k in FEATURES:
        FEATURES[k].append(torch.cat(parts[k]))
    print(f"version {version}: {len(df)} photos read in {time.time() - start:.0f} s")

STORE = {k: torch.stack(v) for k, v in FEATURES.items()}   # [version, photo, ...] on the GPU, half precision
for k, v in STORE.items():
    print(f"{k:10s} {tuple(v.shape)}")
"""))
    out.append(code("""
# Group photos by patient stem (letters at the end of an ID mark sections of the same patient)
# and join groups that share an identical decoded picture. Used only for the loss weights.
stems = np.array([p.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for p in patients])
parent = {s: s for s in np.unique(stems)}
def root(s):
    while parent[s] != s:
        parent[s] = parent[parent[s]]; s = parent[s]
    return s
first = {}
for stem, digest in zip(stems, pixel_hash):
    if digest in first:
        a, b = sorted((root(first[digest]), root(stem))); parent[b] = a
    else:
        first[digest] = stem
groups = np.array([root(s) for s in stems])
print(f"{len(set(pixel_hash))} distinct pictures among {len(df)} files; {len(np.unique(groups))} patient groups")
"""))
    out.append(md("""
## 6. Training

For every split and seed:
- AdamW, learning rate 3 × 10⁻⁴, weight decay 0.05, cosine schedule, batches of 256 photos, 30 epochs.
- Each training photo is drawn as one of its five versions at random.
- Loss = ½ × step-1 cross-entropy (all photos) + ½ × step-2 cross-entropy (malignant photos only), each weighted by 1/√(class photos × patient photos), with mixup in the head's feature space.
- Validation predictions are saved at epochs 5, 10, 20 and 30. The two seeds' probabilities are averaged and **the epoch with the most correct validation answers** is used for test. Test never influences any choice.
"""))
    out.append(code("""
def balanced_weights(labels, group):
    _, index, counts = np.unique(group, return_inverse=True, return_counts=True)
    w = 1 / np.sqrt(np.bincount(labels)[labels] * counts[index])
    return w / w.mean()

def batch_of(version, rows):
    return {name: STORE[name][version, rows].float() for name, _, _ in INPUTS}

@torch.inference_mode()
def predict(model, rows):
    model.eval(); pm, ps = [], []
    for part in torch.as_tensor(rows, device=DEVICE).split(512):
        gate, sub = model(batch_of(torch.zeros_like(part), part))
        pm.append(gate.softmax(1)[:, 1]); ps.append(sub.softmax(1))
    return torch.cat(pm).double().cpu().numpy(), torch.cat(ps).double().cpu().numpy()

def train_head(fit, held, seed, log=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = TwoStepHead(INPUTS).to(DEVICE)
    steps = max(EPOCHS) * math.ceil(len(fit) / BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    index, target = torch.as_tensor(fit, device=DEVICE), torch.as_tensor(y5[fit], device=DEVICE)
    malignant = y5[fit] > 0
    w_gate = torch.as_tensor(balanced_weights(malignant.astype(int), groups[fit]), device=DEVICE, dtype=torch.float32)
    w_sub = np.zeros(len(fit)); w_sub[malignant] = balanced_weights(y5[fit][malignant] - 1, groups[fit][malignant])
    w_sub = torch.as_tensor(w_sub, device=DEVICE, dtype=torch.float32)
    snapshots, states = {}, {}
    for epoch in range(1, max(EPOCHS) + 1):
        model.train(); total = 0.0
        for part in torch.randperm(len(fit), device=DEVICE).split(BATCH):
            x = model.embed(batch_of(torch.randint(0, VERSIONS, (len(part),), device=DEVICE), index[part]))
            lam = float(rng.beta(MIXUP_ALPHA, MIXUP_ALPHA)); perm = torch.randperm(len(part), device=DEVICE)
            x = lam * x + (1 - lam) * x[perm]
            gate, sub = model.gate(x), model.subtype(x)
            loss = 0.0
            for share, order in ((lam, slice(None)), (1 - lam, perm)):
                t, wg, ws = target[part][order], w_gate[part][order], w_sub[part][order]
                m = t > 0
                loss = loss + share * 0.5 * (wg * F.cross_entropy(gate, (t > 0).long(), reduction="none")).mean()
                loss = loss + share * 0.5 * (ws[m] * F.cross_entropy(sub[m], t[m] - 1, reduction="none")).sum() / m.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); schedule.step()
            total += float(loss) * len(part)
        if log is not None:
            log.append(total / len(fit))
        if epoch in EPOCHS:
            snapshots[epoch] = predict(model, held)
            states[epoch] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return snapshots, states

def decide(pm, ps, threshold=0.5):
    return np.where(pm >= threshold, ps.argmax(1) + 1, 0)
"""))
    out.append(code("""
RESULTS, LOSS_CURVE, KEPT = {}, [], {}
for r in SPLITS:
    start = time.time()
    fit, val, test = ROLES[r]["fit"], ROLES[r]["val"], ROLES[r]["test"]
    held = np.concatenate([val, test])
    runs = [train_head(fit, held, seed, LOSS_CURVE if (r == SPLITS[0] and seed == SEEDS[0]) else None) for seed in SEEDS]
    mean = {e: tuple(np.mean([run[0][e][i] for run in runs], axis=0) for i in (0, 1)) for e in EPOCHS}
    hits = {e: int((decide(*mean[e])[:len(val)] == y5[val]).sum()) for e in EPOCHS}
    best = max(EPOCHS, key=lambda e: hits[e])
    RESULTS[r] = dict(val=val, test=test, pm=mean[best][0], ps=mean[best][1], epoch=best)
    if r == 0:
        KEPT = {"epoch": best, "state": runs[0][1][best]}      # seed-812 head of split 0, used for Grad-CAM
    print(f"split {r}: correct validation photos per epoch {hits} → epoch {best} ({time.time() - start:.0f} s)")

plt.figure(figsize=(5, 2.6)); plt.plot(range(1, len(LOSS_CURVE) + 1), LOSS_CURVE, color="black")
plt.xlabel("epoch"); plt.ylabel("training loss"); plt.title("Split 0, seed 812"); plt.tight_layout(); plt.show()
"""))
    out.append(md("""
## 7. How the scores are calculated

For each photo the model gives P(malignant) and four subtype probabilities. The **decision** is benign if P(malignant) < 0.5, otherwise the carcinoma with the highest probability.

| Metric | Definition |
| --- | --- |
| Five-category accuracy | share of photos whose final label (benign, ductal, lobular, mucinous, papillary) is exactly right |
| Binary accuracy | share of photos whose benign/malignant decision is right (a ductal photo called lobular still counts as right here) |
| Malignant subtype recall | among truly malignant photos, the share given the right carcinoma; this is the second number Lang et al. report |
| Recall of a class | among photos of that class, the share labelled as that class |
| Macro F1 | the five classes' F1 scores averaged with equal weight |
| Confidence | probability of the answer given: P(benign) for a benign answer, otherwise P(malignant) × P(subtype given malignant) |

Each number is computed on one split's **test** photos and then averaged over the ten splits, like Lang et al.'s image-level accuracy.
"""))
    out.append(code("""
def scores(y, pm, ps):
    d = decide(pm, ps); mal = y > 0
    row = {"five-category %": 100 * np.mean(d == y), "binary %": 100 * np.mean((d > 0) == mal),
           "malignant subtype recall %": 100 * np.mean(d[mal] == y[mal]),
           "macro F1": f1_score(y, d, labels=range(5), average="macro", zero_division=0)}
    for c, name in enumerate(FIVE):
        row[f"recall {name} %"] = 100 * np.mean(d[y == c] == c)
    return row

per_split = pd.DataFrame({r: scores(y5[R["test"]], R["pm"][len(R["val"]):], R["ps"][len(R["val"]):]) for r, R in RESULTS.items()}).T
validation = pd.DataFrame({r: scores(y5[R["val"]], R["pm"][:len(R["val"])], R["ps"][:len(R["val"])]) for r, R in RESULTS.items()}).T
print("TEST scores per split:")
display(per_split.assign(**{"test photos": [len(R["test"]) for R in RESULTS.values()],
                            "epoch": [R["epoch"] for R in RESULTS.values()]}).round(2))
print("Mean over splits:")
pd.DataFrame({"validation mean": validation.mean(), "test mean": per_split.mean(), "test SD": per_split.std(ddof=1)}).round(2)
"""))
    out.append(code("""
y_test = np.concatenate([y5[R["test"]] for R in RESULTS.values()])
pm_test = np.concatenate([R["pm"][len(R["val"]):] for R in RESULTS.values()])
ps_test = np.concatenate([R["ps"][len(R["val"]):] for R in RESULTS.values()])
mag_test = np.concatenate([df.magnification.to_numpy()[R["test"]] for R in RESULTS.values()])
d_test = decide(pm_test, ps_test)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
cm = confusion_matrix(y_test, d_test, labels=range(5))
share = cm / cm.sum(1, keepdims=True)
axes[0].imshow(share, cmap="Greys", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        axes[0].text(j, i, f"{cm[i, j]}\\n{100 * share[i, j]:.0f}%", ha="center", va="center", fontsize=7,
                     color="white" if share[i, j] > 0.55 else "black")
axes[0].set_xticks(range(5), FIVE, rotation=30); axes[0].set_yticks(range(5), FIVE)
axes[0].set_xlabel("predicted"); axes[0].set_ylabel("true"); axes[0].set_title("Test photos of all splits")
recall = [100 * share[c, c] for c in range(5)]
axes[1].barh(FIVE[::-1], recall[::-1], color="dimgray"); axes[1].set_xlim(0, 100)
for k, v in enumerate(recall[::-1]):
    axes[1].text(v + 1, k, f"{v:.1f}%", va="center")
axes[1].set_title("Recall per class")
by_mag = pd.DataFrame({"five-category": [100 * np.mean(d_test[mag_test == m] == y_test[mag_test == m]) for m in (40, 100, 200, 400)],
                       "binary": [100 * np.mean((d_test[mag_test == m] > 0) == (y_test[mag_test == m] > 0)) for m in (40, 100, 200, 400)]},
                      index=["40×", "100×", "200×", "400×"])
by_mag.plot.bar(ax=axes[2], color=["dimgray", "silver"], rot=0); axes[2].set_ylim(50, 100)
axes[2].set_title("Accuracy per magnification"); axes[2].legend(loc="lower right")
plt.tight_layout(); plt.show()
by_mag.round(2).T
"""))
    out.append(code("""
confidence = np.where(d_test == 0, 1 - pm_test, pm_test * ps_test[np.arange(len(d_test)), np.maximum(d_test - 1, 0)])
bands = [(0, 0.5, "below 50%"), (0.5, 0.7, "50-70%"), (0.7, 0.9, "70-90%"), (0.9, 1.01, "90-100%")]
calibration = pd.DataFrame([{"confidence": label,
                             "share of photos %": 100 * np.mean((confidence >= lo) & (confidence < hi)),
                             "correct %": 100 * np.mean(d_test[(confidence >= lo) & (confidence < hi)] == y_test[(confidence >= lo) & (confidence < hi)])}
                            for lo, hi, label in bands]).set_index("confidence")
plt.figure(figsize=(4.2, 3)); plt.bar(calibration.index, calibration["correct %"], color="dimgray")
plt.ylabel("correct %"); plt.title("Higher confidence, more often right"); plt.ylim(0, 100); plt.tight_layout(); plt.show()
calibration.round(1)
"""))
    out.append(md(f"""
## 8. Our scores next to the benchmarks

Lang et al. publish binary accuracy and malignant subtype recall. Five-category accuracy is our main measure.
"""))
    lang_rows = """    ["Lang's method rebuilt by us, 15% test (see the UNI2-h notebook)", 56.51, 81.71, 56.24],
"""
    mine, theirs = ("70.10", "92.51", "61.76"), ("70.83", "92.62", "62.76")
    out.append(code(f"""
ours = per_split.mean()
benchmarks = [
    ["Lang et al. 2021 paper (ResNet-50 + XGBoost, their own split)", np.nan, 86.22, 57.06],
{lang_rows}    ["Supplied SSL-VL notebook: UNI2-h linear (its own 30% test)", 69.20, 93.78, 59.84],
    ["Supplied SSL-VL notebook: SSL-VL hybrid (its own 30% test)", 68.87, 91.61, 59.56],
    ["{other}, locked project result, 15% test", {theirs[0]}, {theirs[1]}, {theirs[2]}],
    ["{name}, locked project result, 15% test", {mine[0]}, {mine[1]}, {mine[2]}],
    ["{name}, this notebook's run, 15% test", ours["five-category %"], ours["binary %"], ours["malignant subtype recall %"]],
]
pd.DataFrame(benchmarks, columns=["method", "five-category %", "binary %", "malignant subtype recall %"]).set_index("method").round(2)
"""))
    out.append(md(f"""
The **locked project result** ({reference[0]}% five-category, {reference[1]}% binary) is the number we report: the recipe was chosen on validation before test was opened. Re-running this notebook gives slightly different numbers because mixup draws and GPU arithmetic vary from run to run; the split-to-split standard deviation (about 5 points) is much larger than that difference.

Two rows are recorded results from earlier project work, not models this notebook trains: Lang's ResNet-50 + XGBoost rebuilt on the same patients (56.51% / 81.71%, recorded in `docs/BREAKHIS_ONE_PHOTO_RESULTS.md`) and the UNI2-h-only model (70.83% / 92.62%). The UNI2-h-only model and its notebook were retired on December 3, 2026; UNI2-h + CONCH is the model the project and its web application now use.
"""))
    sec = 9
    out.append(md(f"""
## {sec}. Where the model looks: Grad-CAM, as the web application draws it

The maps below are made by the research web application itself: the same model files (the UNI2-h + CONCH head refit on split 0's 58 training patients, seeds 812 and 813 averaged) and the same code (`app/api`) that serve the website, so each panel is exactly what the website shows for that photo. The photos are split-0 **test** photos: the first one of each final class at 200×, shown whether the answer is right or wrong. This model never trained on their patients.

**How a map is made.** The photo is prepared as in section 3 and read by both frozen encoders. For each step, Grad-CAM back-propagates the score of the answer the model gave (benign or malignant at step 1, the predicted carcinoma at step 2) to the patch tokens as they enter the last block of each encoder: the 16 × 16 UNI2-h grid and the 28 × 28 CONCH grid. Each grid gets the standard Grad-CAM map (channel weights = mean gradient, then the ReLU of the weighted token sum); the CONCH map is resampled to 16 × 16, the two are averaged, and the result is scaled to 0–1 within the photo. The class score is the log-odds, log p − log(1 − p), which plays the role of a pre-softmax logit. The website draws the map on the jet scale (red = strongest evidence, blue = weakest) at 50% opacity, cropped to the central 87.5% of the photo the model reads. A map shows where the model drew evidence; it is not a tumour outline.

**Is the map faithful?** In a deletion test on 40 BreakHis photos (8 per final class) run through the app's UNI2-h + CONCH model (`scripts/check_heatmap_faithfulness.py`), blurring the half of the view Grad-CAM rated highest lowered the step-2 probability by 0.29 on average, against 0.16 for a random half and 0.06 for the lowest-rated half (step 1: 0.14, 0.08 and 0.02). Grad-CAM++ uses the same gradients with a weighting that assumes non-negative CNN features; on these transformers it did no better than random (0.16 at step 2, 0.09 at step 1). The first figure below therefore uses Grad-CAM; the second shows Grad-CAM++ on the same photos, as the website's comparison option.

*This section was run on December 3, 2026, after the training run above, with the web application's model on an Apple-silicon GPU.*
"""))
    out.append(code("""
# Grad-CAM exactly as the website makes it: the web application's own model files and code (app/api).
import base64, io, sys
REPO_ROOT = Path(os.environ.get("REPO_ROOT", "..")).resolve()          # this notebook lives in notebooks/
APP_BUNDLE = Path(os.environ.get("APP_BUNDLE", REPO_ROOT / ".local/bundles/uni2h-conch-lang"))
sys.path[:0] = [str(REPO_ROOT / "app/api"), str(REPO_ROOT)]
from breakhis_api.bundles import load_class, read_spec, resolve_weights
from breakhis_api.imaging import decode_image
from breakhis_api.inference import predict
from breakhis_api.registry import resolve_device

spec = read_spec(APP_BUNDLE)
app_device = resolve_device("auto")
app_model = load_class(spec)(spec.folder, resolve_weights(UNI2_WEIGHTS, spec.encoders["uni2h"], "UNI2-h"),
                             resolve_weights(CONCH_WEIGHTS, spec.encoders["conch"], "CONCH"), app_device)
print(f"Web application model: {spec.card['name']} ({APP_BUNDLE.name}) on {app_device}")

def from_data_url(url):
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))

def website_view(result, heatmap=None, opacity=0.5):
    # What the website draws: the photo, the jet map over it at 50% opacity, cropped to the part the model read.
    photo = from_data_url(result["image"]["preview"]).convert("RGBA")
    if heatmap is not None:
        layer = from_data_url(heatmap["overlay"]).convert("RGBA").resize(photo.size)
        layer.putalpha(layer.getchannel("A").point(lambda a: round(a * opacity)))
        photo = Image.alpha_composite(photo, layer)
    x0, y0, x1, y1 = result["heatmaps"][0]["region"]
    w, h = photo.size
    return photo.convert("RGB").crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))

test0, mags = ROLES[0]["test"], df.magnification.to_numpy()
picks = [test0[(y5[test0] == c) & (mags[test0] == 200)][0] for c in range(5) if np.any((y5[test0] == c) & (mags[test0] == 200))]

def website_figure(method, title):
    # One row per photo: the photo, then the step-1 and step-2 maps exactly as the website draws them.
    name = "Grad-CAM++" if method == "gradcam++" else "Grad-CAM"
    fig, axes = plt.subplots(len(picks), 3, figsize=(9.6, 2.55 * len(picks)), layout="constrained")
    answers = []
    for row, i in enumerate(picks):
        result = predict(app_model, spec, spec.id, decode_image(Path(df.path[i]).read_bytes()), "photo.png", method=method)
        step1, step2 = result["heatmaps"]
        p_mal, final = result["step1"]["p_malignant"], result["final"]["label"]
        panels = [(None, f"true: {FIVE[y5[i]]}  |  answer: {final}"),
                  (step1, f"step 1: {step1['target']}  (P(malignant) = {p_mal:.2f})"),
                  (step2, f"step 2: {step2['target']}" + ("" if result["step2"]["applied"] else "  (not applied)"))]
        for col, (heatmap, label) in enumerate(panels):
            axes[row, col].imshow(website_view(result, heatmap)); axes[row, col].set_title(label, fontsize=8)
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
        answers.append({"true class": FIVE[y5[i]], "magnification": f"{mags[i]}×", "answer": final,
                        "P(malignant)": round(p_mal, 3), "confidence": round(result["final"]["confidence"], 3)})
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap="jet"), ax=axes[:, 1:], orientation="horizontal",
                 shrink=0.7, label=f"{name} evidence, scaled 0 to 1 within each photo (blue = least, red = most)")
    fig.suptitle(title, fontsize=10)
    plt.show()
    return pd.DataFrame(answers)

website_figure("gradcam", "Split-0 test photos with the web application's Grad-CAM maps (50% opacity)")
"""))
    out.append(code("""
# The same photos with Grad-CAM++, the website's second method. For comparison only: in the deletion test it did no
# better than random on these transformers. The answers do not change; only the maps do.
_ = website_figure("gradcam++", "The same test photos with the web application's Grad-CAM++ maps (50% opacity)")
"""))
    out.append(md(f"""
## {sec + 1}. The research web application

The same two-step model runs in a local web application. A user uploads photos; each photo is judged on its own, and the app shows the final answer, both steps, a confidence score with how often answers that confident were right on test patients, and Grad-CAM or Grad-CAM++ maps with an opacity slider. The screenshots below come from the running application.
"""))
    out.append(code("""
from IPython.display import Image as Picture, display
shots = [("live-light-uni2h-conch.png", "Analysis screen: photo with Grad-CAM, answer, confidence and both steps"),
         ("live-light-model-card.png", "Model card: test accuracy, recall per class and confidence table"),
         ("light-04-history.png", "History of analysed photos with export"),
         ("live-light-print-report.png", "Printable one-page report")]
if APP_SCREENSHOTS and Path(APP_SCREENSHOTS).is_dir():
    for file, caption in shots:
        if (Path(APP_SCREENSHOTS) / file).exists():
            print(caption)
            display(Picture(filename=str(Path(APP_SCREENSHOTS) / file), width=900))
else:
    print("Set APP_SCREENSHOTS to show the application screenshots.")
"""))
    out.append(md(f"""
## {sec + 2}. Summary

- **Input:** one RGB microscope photo at 40×, 100×, 200× or 400×, prepared as in Lang et al. (256 × 256, central 224 × 224; 448 × 448 for CONCH).
- **Output:** benign, ductal, lobular, mucinous or papillary carcinoma, with P(malignant), the four subtype probabilities, a confidence score and Grad-CAM maps.
- **Protocol:** Lang et al.'s patient counts, ten shuffles, held-out 30% cut into 15% validation and 15% test patients; validation chooses the training length; test is scored once.
- **Locked result:** {reference[0]}% five-category and {reference[1]}% binary accuracy (mean of ten test splits), against 56.51% / 81.71% for Lang's ResNet-50 + XGBoost rebuilt on the same patients.
- **Limitation:** lobular, mucinous and papillary carcinomas are often called ductal. Each training split has only 3 lobular, 4 papillary and 7 mucinous patients; more patients of these types are the clearest route to higher accuracy.
"""))
    return out


def main():
    filename = "02_UNI2-h_CONCH_two_step.ipynb"
    notebook = nbf.v4.new_notebook()
    notebook.cells = cells()
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(notebook, HERE / filename)
    print("wrote", filename, len(notebook.cells), "cells")


if __name__ == "__main__":
    main()
