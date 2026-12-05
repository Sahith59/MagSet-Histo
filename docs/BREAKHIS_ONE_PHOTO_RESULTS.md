# One photo, two steps: final BreakHis results (December 2, 2026)

Every number on this page answers one question about **one microscope photo**. Step 1 decides benign or malignant. If malignant, step 2 names ductal, lobular, mucinous or papillary carcinoma. Photos of all four magnifications (40×, 100×, 200×, 400×) are mixed together, as in Lang et al. Nothing is averaged across photos of a patient. The earlier case-level 82.92% result averaged several photos per case and is retired as a headline.

**December 3, 2026: one served model.** The UNI2-h-only model was retired from the research app and its notebook was archived. UNI2-h + CONCH (Lang-exact) is the model the app serves and the notebook `notebooks/02_UNI2-h_CONCH_two_step.ipynb` documents. The UNI2-h rows below stay as recorded results.

## Protocol

Lang et al. (SPIE 2021, Table 4) list how many patients of each type were held out, not which ones. We use the supplied SSL-VL ZIP's ten shuffles, which follow those counts: 58 training patient IDs, and 10 ductal, 2 lobular, 2 mucinous, 2 papillary and 7 benign held out. The held-out 30% is then cut by patient into 15% validation (11 IDs) and 15% test (12 IDs). Validation chooses settings; test is opened once. Scores are the mean over the ten test splits of per-photo accuracy. Related filename stems can cross training and test, because Lang counts patient IDs. These photos were used in earlier project work, so all results are development evidence, not a fresh external test. [Protocol](BREAKHIS_LANG_PROTOCOL_PLAN.md)

## Results

| Model | Image processing | Five-category | Binary |
| --- | --- | ---: | ---: |
| **UNI2-h** | **Lang-exact** | **70.83% (SD 4.66)** | **92.62%** |
| **UNI2-h + CONCH** | **Lang-exact** | **70.10% (SD 5.62)** | **92.51%** |
| UNI2-h, frozen, mixup head | whole photo | 72.32% (SD 4.42) | 93.18% |
| UNI2-h, LoRA fine-tuned, flip averaging | whole photo | 71.66% (SD 4.15) | 93.13% |
| UNI2-h, average of the two above | whole photo | 72.35% (SD 4.53) | 93.15% |
| UNI2-h + CONCH, frozen, mixup head | whole photo | 70.46% (SD 5.27) | 92.77% |
| UNI2-h + CONCH, LoRA fine-tuned | whole photo | 69.27% (SD 5.70) | 91.52% |
| Lang ResNet-50 + XGBoost, rebuilt | Lang-exact | 56.51% | 81.71% |

"Lang-exact" means Lang's image handling: squash to 256 × 256, random rotation in [−90°, 90°] and horizontal flip during training, a 224 center crop, ImageNet normalization, and clean test photos. CONCH receives the proportional 512 → 448 version. "Whole photo" reads the full field at 224 × 336 with stain and flip augmentation.

**Reproduction check.** Scored on the full held-out 30% as in the paper, our rebuild of Lang's ResNet-50 + XGBoost method gives 85.11% binary and 59.66% malignant subtype recall. The paper reports 86.22% and 57.06%. Lang's exact pipeline with only the reader swapped to UNI2-h gives 70.49% five-category and 93.04% binary on the same full 30%.

**The three supplied techniques.** Non-local attention, spatial sequence (one-step ConvLSTM gate) and global context were applied to UNI2-h and CONCH patch tokens. Each changed accuracy by less than one point. The global-context block is part of the final heads. [Technique study](BREAKHIS_ATTENTION_HYBRID_PLAN.md) · [Scores](../outputs/attention-dual/)

**Where the errors are.** Lang-exact UNI2-h test recall is 86.7% benign, 83.2% ductal, 43.1% lobular, 42.3% mucinous and 10.1% papillary. Each training split has only 3 lobular, 4 papillary and 7 mucinous patients. More rare-type patients would help more than further modelling: fine-tuning (R1), richer frozen readouts (R2) and their average all land at about 71–72% on whole photos.

## Confidence

The app reports confidence as the probability of the answer it gives: P(benign) for a benign answer, otherwise P(malignant) × P(subtype | malignant). Confidence bands were fixed before counting. On the test photos of all ten splits (11,218 photos), Lang-exact UNI2-h was right:

| Confidence | Share of photos | Correct |
| --- | ---: | ---: |
| 90–100% | 39.2% | 89.6% |
| 70–90% | 31.8% | 71.7% |
| 50–70% | 20.1% | 51.7% |
| below 50% | 9.0% | 31.5% |

UNI2-h + CONCH is similar (88.8% correct at 90–100% confidence). Low-confidence answers are the ones to send for review.

## Heatmaps

The app explains each answer with Grad-CAM on the UNI2-h patch tokens entering the last transformer block and CONCH's tokens at the same point; the two maps are averaged. Each map explains the class the model chose, using its log-odds as the class score, and is drawn on the jet scale over the central part of the photo the model reads. A deletion test run through the app's UNI2-h + CONCH model on 40 BreakHis photos (8 per class) blurred half of that view and re-scored the photo:

| Half blurred | Step 1 drop, Grad-CAM | Step 2 drop, Grad-CAM | Step 1 drop, Grad-CAM++ | Step 2 drop, Grad-CAM++ |
| --- | ---: | ---: | ---: | ---: |
| Highest-rated (red) | 0.143 | 0.294 | 0.085 | 0.163 |
| Random | 0.078 | 0.164 | 0.078 | 0.164 |
| Lowest-rated (blue) | 0.023 | 0.061 | 0.055 | 0.100 |

Grad-CAM points at what the model uses. Grad-CAM++ assumes non-negative CNN features and does no better than random on these transformers, so the app offers it for comparison only. The retired UNI2-h-only model gave the same picture (step 2: 0.327, 0.152 and 0.060 for Grad-CAM). Neither method shows where tumour is: BreakHis has no region annotations, so that needs a pathologist's review. The notebook's Grad-CAM figure is made with the app's own model and code on split-0 test photos. [Summary](../outputs/one-photo/heatmap-deletion-test-uni2h-conch-lang.json) · [UNI2-h-only summary](../outputs/one-photo/heatmap-deletion-test-uni2h-lang.json) · [Script](../scripts/check_heatmap_faithfulness.py)

## Evidence

- Lang-protocol arm means: [lang-protocol-arm-means.csv](../outputs/one-photo/lang-protocol-arm-means.csv)
- Test openings: [Lang-exact](../outputs/one-photo/lang-exact-test-opening.json) · [whole-photo average](../outputs/one-photo/whole-photo-ensemble-test-opening.json)
- Validation confidence table: [confidence-bins-validation.json](../outputs/one-photo/confidence-bins-validation.json)
- Method notes: [frozen readouts and mixup (R2)](R2_FROZEN_METHODS.md) · [LoRA fine-tuning (R1)](R1_ENCODER_ADAPTATION.md)
- Application: [app/](../app/) with its [interface contract](../app/CONTRACT.md)
