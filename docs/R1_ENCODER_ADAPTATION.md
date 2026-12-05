# R1: end-to-end encoder adaptation on single photos (Lang protocol)

December 1-2, 2026. Research agent R1. Private run directory on the cluster:
`$R/runs/r1-finetune-20261201/` (R = `$MAGSET_ROOT`, the cluster project root). Local copies of
predictions and reports: `.local/r1/`.

## Question

Can adapting UNI2-h itself (rather than training heads on frozen, cached features) raise single-photo test
accuracy on the user's protocol, for (A) UNI2-h only and (B) UNI2-h + CONCH? Targets: at least 80%
five-category and more than 95% binary. Baselines (test, mean of 10 splits): (A) 70.67 / 92.26,
(B) 68.74 / 91.39; nested per-split selection 69.17 / 91.33 and 68.23 / 91.45.

## Protocol (unchanged)

- Lang patient split from the supplied ZIP (`split_{r}.npz`, r = 0..9): training = every photo outside
  `test_idx` (58 patient IDs). The held-out IDs are cut by `patient_halves()` from
  `scripts/run_lang_protocol.py`, imported unchanged, into validation (11 IDs) and test (12 IDs). The script
  asserts 58 / 11 / 12 disjoint IDs. Related filename stems can cross train/test in these splits (Lang counts
  patient IDs); the split was not changed.
- One photo in, one answer out. Dual step: gate P(malignant) >= 0.5, then the 4-way subtype (DC LC MC PC).
- Prediction files follow the shared format (validation rows first, `n_val`, `y5`, `patient`, `<arm>__pm`,
  `<arm>__ps`), so `scripts/report_lang_protocol.py` works on the merged files.

## Model

- Input: the whole 700x460 field (the 74 photos at 700x456 are centre-cropped to the 700:460 aspect and resized),
  resized to 448x682; UNI2-h sees 224x336 (resize to 224x341, centre crop; 16x24 patch grid), CONCH sees the
  centre 448x448 crop with its own normalisation.
- UNI2-h (ViT-H/14, 24 blocks, 8 registers) loaded and SHA-256-checked as in `magset/native_fields.py`.
  Frozen blocks run in bf16 without gradients; the last N blocks are adapted.
- Head: `DualStep(kind, "globalctx")` from `magset/attention_heads.py` (unchanged) on the CLS token and 2x2-pooled
  patch tokens (8x12); for (B) also the frozen CONCH 512-d pre-projection vector and 4x4-pooled trunk tokens (7x7).
- Loss: 0.5 gate CE + 0.5 subtype CE on malignant photos, with the baseline's tempered weights
  1/sqrt(class photos x patient photos), label smoothing 0.1.
- Augmentation on the GPU, per photo: HED stain scaling +-15% and shift +-0.03, brightness/contrast/saturation
  +-10%, random zoom 0.65-1.0 of the field with translation, rotation +-15 degrees (reflection padding),
  horizontal/vertical flips.
- Optimiser: AdamW, head lr 3e-4, encoder lr per recipe, weight decay 0.05 on matrices, warm-up then cosine,
  gradient clipping 1.0, batch 32, 8 epochs, EMA (0.995) of all trainable weights used for evaluation.
- Evaluation at epochs 2, 4, 6, 8: clean view and 4-flip TTA (identity, H, V, HV of the same photo).
- Checkpoint choice per split uses that split's validation rows only (`valsel` arms).

Code: `magset/r1_adapt.py`, `magset/r1_bundle.py`, `scripts/r1_cache_fields.py`, `scripts/r1_train.py`,
`scripts/r1_report.py`, `scripts/r1_make_bundle.py`, `scripts/r1_check_bundle.py`, `slurm/r1_train.sbatch`,
`tests/test_r1_adapt.py`.

## Pilot (splits 0 and 1, validation rows only)

Each recipe ran once (seed 812) on splits 0 and 1 (A40, jobs 5132298-5132301 and 5132327-5132329). `valsel` =
each split's own validation chooses the evaluated epoch. Reference: the frozen-token baseline
`uni-field-globalctx-tta` scores 76.86 / 96.46 on the same two validation sets.

| Recipe | What is trained | Trainable params | Val five / binary (valsel, best view) | Decision |
| --- | --- | ---: | ---: | --- |
| f0 | Frozen UNI2-h, on-the-fly augmentation, head only (control) | 0.81 M | 77.77 / 96.42 (clean) | control |
| l4 | LoRA r8 on qkv/proj/fc1/fc2, last 4 blocks, 8 epochs | 1.60 M | 77.37 / 97.16 (TTA) | dropped |
| l12 | same, last 12 blocks, 8 epochs | 3.18 M | 78.56 / 97.70 (clean) | peaked at epoch 2, replaced by short schedule |
| u2 | last 2 blocks unfrozen, lr 1e-5, layer decay 0.8, 8 epochs | 57.5 M | 77.49 / 96.38 (clean) | dropped |
| **l12s** | LoRA last 12 blocks, 4-epoch schedule | 3.18 M | **78.82 / 98.31 (TTA)**, 78.50 / 98.12 (clean) | **locked** |
| l24s | LoRA all 24 blocks, 4-epoch schedule | 5.53 M | 78.91 / 97.61 (clean), 78.41 / 97.52 (TTA) | tied on five (+0.09 = 1-2 photos), lower binary and macro F1, 35% more GPU time: not locked |
| l12sb | l12s + logit adjustment (tau 1) on the subtype loss | 3.18 M | 76.87 / 96.69 | dropped: LC/MC recall rose to 40-51 / 55-57 but DC fell to 86-87 |

Every recipe peaked at the first evaluated epochs and lost validation accuracy with more training (benign and
lobular/papillary recall fall as the model fits the 58 training patients), the same overfitting signature as the
earlier Midnight LoRA and supervised CNN work. Across the two splits, the l12s recipe chose epoch 1 on both splits;
epochs 3-4 never won. The locked run therefore stops after epoch 2 (the cosine schedule is unchanged, so epochs 1
and 2 are identical to the pilot's) and each split's validation picks epoch 1 or 2. The lock record is
`.local/r1/LOCK.md`; it was written before any R1 test row was scored.

## Locked runs (all 10 splits)

Array job 5132627 (A40, 18 tasks, at most 4 at once): UNI2-h + CONCH on splits 0-9 and UNI2-h on splits 2-9;
UNI2-h splits 0-1 are the pilot l12s runs (same code path, seed and schedule for epochs 1-2). For (B), CONCH is
frozen and only UNI2-h's adapters and the head are trained. Test was opened once, after the lock, with
`scripts/r1_report.py final` (`.local/r1/final/final.json`, `by-split.csv`). The official
`scripts/report_lang_protocol.py`, run on the merged files together with the baseline arms
(`.local/r1/merged-with-baseline-report/`), chooses these same R1 arms by validation for both architectures.

Test, mean of 10 splits (SD over splits); every split's epoch is chosen on its own validation patients:

| Model | Five | Binary | Mal. subtype recall | Macro F1 | Benign | DC | LC | MC | PC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A1** UNI2-h LoRA, 4-flip TTA | **71.66** (4.15) | **93.13** (4.23) | 64.19 | 0.531 | 86.5 | 85.4 | 47.5 | 36.9 | 13.6 |
| A2 UNI2-h LoRA, single view (= app bundle) | 71.46 (4.44) | 93.05 (4.07) | 63.94 | 0.528 | 86.4 | 85.3 | 45.7 | 36.9 | 13.7 |
| A nested (epoch x view per split) | 71.69 (4.21) | 93.16 (4.23) | 64.19 | 0.530 | 86.6 | 85.6 | 46.9 | 36.9 | 13.4 |
| Baseline A: frozen tokens + globalctx, TTA | 70.67 | 92.26 | 63.52 | 0.51 | 84.9 | 86.3 | 44.2 | 29.2 | 16.5 |
| Baseline A nested | 69.17 | 91.33 | | | | | | | |
| **B1** UNI2-h LoRA + frozen CONCH, 4-flip TTA | **69.27** (5.70) | **91.52** (4.73) | 63.38 | 0.485 | 80.9 | 88.5 | 42.0 | 26.7 | 11.2 |
| B2 same, single view (= app bundle) | 69.05 (5.77) | 91.39 (4.67) | 63.20 | 0.485 | 80.6 | 88.3 | 41.4 | 26.3 | 12.0 |
| B nested (epoch x view per split) | 69.10 (5.78) | 91.42 (4.75) | 63.28 | 0.483 | 80.6 | 88.6 | 41.1 | 26.2 | 11.4 |
| Baseline B: concat + globalctx, Lang preprocessing | 68.74 | 91.39 | | | | | | | |
| Baseline B nested | 68.23 | 91.45 | | | | | | | |

Validation (same selection, in-sample): A1 75.31 / 95.98, B1 75.00 / 95.61 (baselines 74.69 / 95.53 and
74.69 / 95.58). Paired with the baseline on the same test photos, A1 gains +0.99 five (7/10 splits better) and
+0.88 binary (9/10); B1 gains +0.53 five (6/10) and +0.13 binary (6/10). The baselines average two seeds; R1 is
one seed, so a +1 point difference is within the split-to-split spread (SD about 4 points).

**Neither target is reached.** The best locked model (A1) is 71.66% five-category and 93.13% binary: 8.3 points
short of 80% and 1.9 points short of 95%. Adding CONCH did not help after adapting UNI2-h (B1 is 2.4 points below A1
on test, with lower benign recall). Lobular and mucinous recall rose versus the frozen baseline (47.5 vs 44.2,
36.9 vs 29.2), papillary stayed near 14%.

What the evidence says: end-to-end adaptation of UNI2-h fits the 58 training patients within one to two epochs
and then degrades on new patients; the useful window is short and the gain over frozen features is about one
point. Rare-subtype errors (3 LC / 7 MC / 4 PC training patients) remain the bottleneck; logit adjustment moved
errors between DC and the rare subtypes rather than removing them.

## App bundles

`.local/r1/bundles/r1-uni2h-l12s-split0/` (id `uni2h`) and `.local/r1/bundles/r1-uni2h-conch-l12s-split0/`
(id `uni2h-conch`); cluster copies under `$R/runs/r1-finetune-20261201/bundles/`. Each holds `bundle.json`
(format `breakhis-app-bundle-v1`, `python: magset.r1_bundle:Bundle`, encoder SHA-256, threshold 0.5, model card
with the A2 / B2 test numbers) and `trainable.pt` (LoRA, final norm and head tensors only; no licensed encoder
weights). They are the split-0 models (trained on split 0's 58 training patients; epoch 1 for UNI2-h, epoch 2 for
UNI2-h + CONCH, chosen on split-0 validation), single view. Load with
`Bundle(folder, uni_weights, conch_weights_or_None, device)`; `preprocess(PIL image)` returns `{"work": [1,3,448,682]}`,
`forward` returns gate logits [1,2] and subtype logits [1,4], `cam_layers()` returns
`{"uni2h": (tap, (16, 24))}` plus `{"conch": (tap, (28, 28))}` for the hybrid; the taps output patch tokens
[1, h*w, C] (UNI2-h: the input to the last block) and make them differentiable for Grad-CAM even when frozen.
`scripts/r1_check_bundle.py` (jobs 5132691, 5132692) loaded each bundle with the real weights on a GPU, ran six
validation photos one at a time from the raw PNGs, computed Grad-CAM gradients on every cam layer, and matched the
training job's saved probabilities within 0.0027 (UNI2-h) and 0.0034 (hybrid) (bf16 training vs fp32 bundle);
the 15 unit tests also passed there (`check.json` in each bundle).
