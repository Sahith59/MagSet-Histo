# BreakHis SSL-VL notebook results

All 14 methods in the supplied notebook ran on all 10 splits. The figures, per-subtype results, paired comparisons, ablation studies and 1,000-draw bootstrap analysis completed. The final cell produced 15 individual Grad-CAM++ panels and a combined figure for KnoCo. These show which parts of an image influenced a prediction.

The highest average five-category image accuracy was 69.20% for uni2_linear. The highest average benign/malignant image accuracy was 93.78% for uni2_linear.

## What the scores count

The input is one BreakHis microscope image taken at 40×, 100×, 200× or 400×. A correct final answer must be benign or the correct carcinoma type (ductal, lobular, mucinous or papillary). A correct binary answer only has to distinguish benign from malignant. Macro F1 gives each of the five classes equal weight.

Each split held out 23 filename identifiers and used 58 to fit the trainable models. The notebook used four folds inside training to choose the settings for its neural classifiers. Each percentage below is the average of ten held-out image accuracies, giving every split equal weight. The 7,909 source images come from 81 distinct filename identifiers. The ten splits reuse images and identifiers. The exact identifiers stayed apart within each split, although 3–7 related filename stems crossed roles. Clinical patient identity is unresolved. For methods that standardize features, the notebook calculates the mean and scale once on all 58 outer training identifiers. This lets the inner validation folds influence scaling, while the outer test images stay excluded.

| Notebook method | Five-category accuracy | Benign/malignant accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| uni2_linear | 69.20% | 93.78% | 0.5147 |
| sslvl | 68.87% | 91.61% | 0.5264 |
| uni2_mlp | 68.83% | 92.92% | 0.4954 |
| lang_xgb_single5 | 62.05% | 83.80% | 0.3592 |
| lang_xgb_dual | 60.33% | 84.06% | 0.3532 |
| conch_linear | 59.00% | 86.84% | 0.4557 |
| knoco_aux8 | 58.80% | 85.90% | 0.4602 |
| knoco_lam0 | 58.54% | 85.88% | 0.4469 |
| knoco | 58.33% | 85.28% | 0.4544 |
| knoco_mono | 58.00% | 85.20% | 0.4558 |
| conch_linear_single5 | 55.11% | 84.53% | 0.4390 |
| zs_decomp_knowledge | 50.40% | 79.78% | 0.4216 |
| zs_decomp_generic | 48.69% | 73.85% | 0.3741 |
| zs_mono | 47.58% | 77.86% | 0.3838 |

## What limited five-category accuracy

UNI2-h linear recognized 95.81% of malignant images as malignant and named the correct carcinoma on 59.84% of malignant images. It identified 76.37% of ductal, 47.96% of lobular, 32.31% of mucinous and 16.54% of papillary images. SSL-VL reached the highest macro F1 (0.5264). The notebook’s corrected paired test for that metric against UNI2-h linear gave p = 0.4847.

## Grouped result

Averaging probabilities by filename identifier and true label within each split gave UNI2-h linear 173/235 correct five-category decisions (73.62%) and 225/235 correct binary decisions (95.74%). The same identifiers can enter multiple test splits. The earlier 16-case capstone evaluated a different split and set of microscope zoom combinations.

## Result files

[All 14 methods](scorecard.csv) · [Individual split scores](all_splits_raw.csv) · [Image means and standard deviations](table1_image_level.csv) · [Grouped results](table2_case_level.csv) · [Recall for each subtype](per_subtype_recall.csv) · [Bootstrap intervals](bootstrap_ci.csv) · [Paired comparisons](paired_tests.csv) · [Ablations](ablations.csv)
