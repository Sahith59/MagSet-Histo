# R2: frozen UNI2-h / CONCH representations and decision rules (Lang protocol)

Status: complete, December 1, 2026. Test was opened once, for two locked candidates per architecture.

**Result in one line.** A frozen UNI2-h head trained with feature mixup reached **72.32% five-category / 93.18% binary** on the Lang test splits (mean of 10, SD 4.42 / 4.26). That is 1.73 / 0.98 points above the matched head without mixup, which it beat in 10 of 10 splits. It does not reach the 80% five-category or 95% binary targets. The best UNI2-h + CONCH candidate reached 70.46% / 92.77%. Its CONCH text prior had added about 2 validation points, and that gain did not hold on test.

## Protocol
- Lang et al. patient split, 10 outer shuffles from the supplied ZIP. Training is the 58 other patient IDs (27 DC, 3 LC, 7 MC, 4 PC, 17 benign). The held-out 30% is cut by `patient_halves()` into 11 validation and 12 test patient IDs, unchanged. Related filename stems can cross training and test; patient IDs never do.
- One photo in, one answer out. Dual step: gate P(malignant) >= 0.5, then the subtype head (DC, LC, MC, PC), applied only to photos the gate calls malignant.
- Development reads validation rows only (`scripts/r2_score.py`). Test rows are scored only through `open_test`. It logs each opening to `.local/r2/test-openings.json` and refuses a third candidate per architecture.
- Every head: 2 seeds (812, 813), checkpoints at epochs 5/10/20/30, the checkpoint chosen per split by validation hits, as in the baseline runner. The harness reproduces the baseline `uni-field-globalctx` validation numbers exactly. Validation scores therefore include the optimism of choosing the epoch on the same rows, for every arm alike.
- Report: mean over 10 splits of photo-level accuracy (five-category and binary), malignant subtype recall, macro F1, per-class recall, SD over splits.

## What was tried (validation only)
Readouts of frozen UNI2-h (cached for the clean photo and four stain-jittered, flipped copies):

| Readout | What the encoder sees |
| --- | --- |
| Field (`field/*`, baseline) | Whole photo resized to 224x336: CLS plus the 16x24 patch grid pooled to 8x12. CONCH: 448 center view, 512-d embedding and 7x7 token grid. |
| Lang (`lang/*`) | Lang's 256 squash and 224 crop. |
| Native (`native/field_*`) | Full-resolution 700x448 crop (UNI2-h at dynamic size, 32x50 patches): CLS, patch mean and register mean of the final block, CLS and patch mean of blocks 12, 16 and 20, and the patch grid pooled to 8x12. |
| Tiles (`native/tile_*`) | Six native 224 tiles (3x2) and two CONCH 448 tiles, pooled by gated attention (Ilse et al. 2018) or a mean. |

A logistic-probe screen (`scripts/r2_probe.py`) put the field CLS first (73.1% five-category on validation). The native final CLS gave 72.0%, the tile CLS mean 72.4% and intermediate-block CLS 66–71%. Heads (`magset/r2_heads.py`, `scripts/r2_fit.py`) then varied inputs, class/patient weighting, width, a linear variant and mixup on the hidden embedding (Beta 0.2, 0.4, 1.0). Mean validation over 10 splits, clean single view:

| Arm | Five | Binary | Macro F1 |
| --- | ---: | ---: | ---: |
| Baseline recipe, field UNI2-h (`base`) | 74.61 | 95.63 | .531 |
| + mixup 0.4 (`base_mix`) | **75.50** | 95.93 | .546 |
| + mixup 0.4, dropout 0.6 / mixup 1.0 / mixup 0.2 | 75.43 / 75.33 / 75.17 | 96.02 / 96.06 / 95.91 | |
| Native field, mixup / native + blocks 12-20, mixup / tiles, mixup / field + native + tiles, mixup | 74.22 / 73.47 / 73.24 / 74.84 | 94.97 / 95.28 / 95.48 / 95.90 | |
| Baseline recipe, UNI2-h + CONCH (`joint`) | 74.21 | 95.62 | .522 |
| UNI2-h + CONCH, mixup (`joint_mix`) | 75.63 | 96.05 | .545 |
| `joint_mix` + CONCH text prior (both prompt sets, weight 0.25) | **77.53** | 96.05 | .610 |

Decision rules on saved probabilities (`magset/r2_decide.py`):
- **CONCH zero-shot text prior on the subtype step.** Add `0.25 * log softmax(scale * cos(CONCH image embedding, text prototype))` over the four carcinoma prototypes to the subtype log-probabilities. The prototypes (`scripts/r2_text_prototypes.py`) average 22 templates over class names, textbook morphology, or both. They were written before any photo was looked at. On validation the weight 0.15–0.35 formed a plateau at 77.3–77.7%, improving 7–8 of 10 splits. 0.25 came from the coarse grid {0.25, 0.5, 1}.
- Gate thresholds 0.40–0.60 changed five-category by at most ±0.6. A validation-tuned subtype logit bias gained at most 0.3. Neither was kept.
- Ensembles of mixup heads did not beat the single `base_mix` head.

## Locked candidates (recorded 2026-12-01 23:09 EST, before any test row was read)
Clean single-view predictions only (no test-time augmentation). Each candidate is therefore a pure function of one photo's pixels and is exactly what the app bundle computes. Private lock record with result-file hashes: `.local/r2/locked.json`.

| Architecture | Candidate | Selection | Validation five / binary (mean of 10 splits) |
| --- | --- | --- | ---: |
| A, UNI2-h only | A1 `base_mix` | Global: top mean validation among bundle-compatible UNI2-h-only arms | 75.50 / 95.93 |
| A, UNI2-h only | A2 nested | Per split, best split-r validation arm of 15 UNI2-h-only R2 arms | n/a |
| B, UNI2-h + CONCH | B1 `joint_mix` + CONCH text prior | Global: top mean validation among B arms (0.01-pt tie with `base_mix` + names prior, broken by binary) | 77.53 / 96.05 |
| B, UNI2-h + CONCH | B2 nested | Per split, best split-r validation arm of 11 UNI2-h + CONCH arms | n/a |

Global selection uses all ten splits' validation rows, and a validation patient of one split can be a test patient of another. The nested candidates avoid that.

## Test results (opened once, 2026-12-01 23:09 EST)
Mean over 10 test splits (12 patients each, 11,218 photos in total), photo level:

| Candidate | Five-category (SD) | Binary (SD) | Macro F1 | Benign | DC | LC | MC | PC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A1 UNI2-h, mixup head** | **72.32 (4.42)** | **93.18 (4.26)** | .526 | 87.5 | 87.1 | 40.8 | 39.6 | 13.7 |
| A2 nested, UNI2-h pool | 71.08 (6.19) | 93.01 (4.03) | .51 | 87.0 | 85.6 | 42.4 | 34.3 | 11.3 |
| B1 UNI2-h + CONCH, mixup head + text prior | 70.46 (5.27) | 92.77 (4.48) | .513 | 87.0 | 81.9 | 49.0 | 29.1 | 16.7 |
| B2 nested, UNI2-h + CONCH pool | 70.34 (5.68) | 92.61 (4.48) | .49 | 86.2 | 85.5 | 44.1 | 24.7 | 13.7 |
| Reference (earlier opening): UNI2-h baseline head, clean / TTA | 70.60 / 70.67 | 92.20 / 92.26 | .51 | | | | | |
| Reference: UNI2-h + CONCH baseline head, clean | 70.07 | 91.92 | .49 | | | | | |

- A1 against the matched head without mixup (same features, splits and selection): +1.73 five-category (better in 10/10 splits, SD of the difference 1.15) and +0.98 binary (10/10). Against the earlier best, the TTA baseline: +1.66 (9/10) and +0.92 (8/10).
- A1's own gate followed by "always ductal" scores 69.12%. The subtype step adds 3.2 points over that.
- The text prior moved the subtype trade-off on test as it did on validation: LC 49.0 and PC 16.7 against A1's 40.8 and 13.7. It cost 5 points of DC recall, and DC is most test photos, so five-category fell. B1 is 0.39 points above the UNI2-h + CONCH baseline head (5/10 splits).
- Nested selection did worse than the global choices in both architectures. With 11 validation patients per split (one LC, one MC, one PC), per-split choices are noisy.
- Not reached: 80% five-category, 95% binary. Rare carcinoma types remain the bottleneck, with test recall 14–41% for PC, MC and LC.

## App bundles
`magset/r2_bundle.py:Bundle` implements the `app/CONTRACT.md` bundle interface. Pixels pass through frozen UNI2-h (and CONCH), then the saved torch heads, then the optional text prior. Grad-CAM taps the UNI2-h patch tokens entering the last block (16x24 grid for the field view). Heads load with `torch.load(weights_only=True)`. Encoders are shared between bundles in one process and accept the backend's compact UNI2-h copy.

| Bundle | Recipe | Deployed heads |
| --- | --- | --- |
| `uni2h` | A1 | `base_mix` refit on Lang split 0's 58 training patients (seeded), clean-checkpoint epoch 5 chosen on split 0 validation, 2 seeds |
| `uni2h-conch` | B1 | `joint_mix` refit on split 0, epoch 10, 2 seeds, plus the CONCH text prior (both prompt sets, weight 0.25) |

The card evaluation is the 10-split test mean of the locked candidate. On split 0's own test patients the deployed refits score 70.19 / 96.99 (`uni2h`) and 69.13 / 96.31 (`uni2h-conch`). Mixup draws are now seeded per training seed, so the refit is reproducible; the 10-split runs used unseeded draws.

Verification (cluster job 5132654, A40, `verification.json` in each bundle):
- The bundles were loaded through the backend's own `read_spec`, `load_class` and `smoke_check`. 600 held-out photos of split 0 (303 validation, 297 test) were then scored from raw PNGs. Both bundles agreed with the saved clean predictions on 600/600 final decisions. Max P(malignant) difference: 0.0013 (`uni2h`) and 0.0016 (`uni2h-conch`), from fp32 inference versus fp16 cached features.
- Scoring two different photos as one batch matched scoring them alone to within 3e-7.
- Grad-CAM and Grad-CAM++ through `breakhis_api.cam` gave finite, non-constant 16x24 maps for the malignant and top-subtype targets.
- Time per photo on the A40, from reading the PNG through the encoders and heads, without CAM: 0.05 s (`uni2h`) and 0.10 s (`uni2h-conch`).
- On the Mac, the backend venv discovers both bundles ahead of the interim ones and loads their heads; the app test suite passes (72). A full local prediction waits for the UNI2-h weights, which were still downloading.

## Lang-exact bundles (served as `uni2h` and `uni2h-conch`)
The user then required Lang et al.'s exact input. That means the whole photo squashed to 256x256, rotation in [-90, 90] and horizontal flip for training, a 224 center crop and ImageNet normalization, with clean test photos. CONCH uses the proportional 512 squash and 448 crop. The coordinator chose the Lang-exact candidates on mean validation over the 10 splits, from Lang-preprocessed, clean, single-view arms, and scored test once (`.local/lang-protocol-20261201/lang-exact-opening.json`). Test, mean of 10 patient splits:

| Bundle | Recipe | Validation five / binary | Test five (SD) / binary | Macro F1 | Benign / DC / LC / MC / PC recall |
| --- | --- | ---: | ---: | ---: | --- |
| `uni2h-lang` (id `uni2h`), "UNI2-h (Lang preprocessing)" | `lang_mix` | 75.07 / 96.31 | 70.83 (4.66) / 92.62 | .516 | 86.7 / 83.2 / 43.1 / 42.3 / 10.1 |
| `uni2h-conch-lang` (id `uni2h-conch`), "UNI2-h + CONCH (Lang preprocessing)" | `joint_lang_mix` | 75.23 / 95.88 | 70.10 (5.62) / 92.51 | .492 | 86.6 / 85.0 / 37.8 / 34.1 / 10.4 |

- **Fit.** Heads were refit, seeded, on split 0's 58 training patients; the clean-checkpoint epoch, 30 for both, was chosen on split 0 validation. No test score was computed for the refits.
- **Bundle view.** `magset/r2_bundle.py` adds the `lang` view: a PIL bilinear squash, then the centered crop, exactly the clean branch of `scripts/cache_attention_tokens.py`. Grad-CAM uses the 16x16 UNI2-h grid. `cam_box` maps the grid onto the central 87.5% of the photo in each direction: (43.75, 28.75, 656.25, 431.25) on 700x460.
- **Cluster verification (job 5132684).** On 600 split-0 held-out photos scored from raw PNGs, 600/600 decisions matched the saved predictions for each bundle. Max P(malignant) difference was 0.0022 / 0.0026. Batch versus single differed by at most 3.5e-6. Grad-CAM and Grad-CAM++ gave non-constant 16x16 maps.
- **Mac check.** The backend's `ModelRegistry` loaded both on CPU (health "ok") and predicted with both Grad-CAM methods.
- **Earlier bundles.** The whole-field bundles were moved to `.local/bundles/uni2h-field` and `uni2h-conch-field`, with ids `uni2h-field` and `uni2h-conch-field`. The backend ignores them because those ids are not in its model list.

## Files
- Code: `magset/r2_heads.py`, `magset/r2_decide.py`, `magset/r2_tiles.py`, `magset/r2_bundle.py`; `scripts/r2_extract_native.py`, `r2_fit.py`, `r2_probe.py`, `r2_text_prototypes.py`, `r2_compose.py`, `r2_score.py`, `r2_build_bundle.py`; `slurm/r2_*.sbatch`; `tests/test_r2_*.py`.
- Private: predictions `.local/r2/results/{w1,w1b,w1c,n1,n2,prior,deploy}`, lock `.local/r2/locked.json`, test log `.local/r2/test-openings.json`, per-split test `.local/r2/test-by-split.csv`, cards `.local/r2/cards/`, bundles `.local/bundles/uni2h`, `.local/bundles/uni2h-conch`. Cluster run: `runs/r2-frozen-20261201/`.
