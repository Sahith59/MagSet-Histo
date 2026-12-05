# One photo, two steps, on Lang's patient split with 15% validation and 15% test

Fixed December 1, 2026 before these fits.

**Split.** Lang et al. (SPIE 2021, Table 4) give patient counts and say patients are reshuffled each fold. They do not list patient IDs, so exact membership cannot be recovered. We use the supplied ZIP's ten shuffles, which follow Lang's counts: 58 training IDs, with 10 ductal, 2 lobular, 2 mucinous, 2 papillary and 7 benign IDs held out. Each held-out 30% is cut by patient ID into validation (5 DC, 1 LC, 1 MC, 1 PC, 3 benign) and test (5, 1, 1, 1, 4), seeded by split. Lang's rule is that no patient ID is on two sides. Related filename stems can still cross, as in the ZIP.

**Method.** One photo of any zoom goes in. Step 1 is benign or malignant, learned on all training photos. Step 2 names the type, learned on malignant training photos. `lang` preprocessing follows the paper (256 × 256, rotation −90 to 90, horizontal flip, 224 center crop, ImageNet scaling; training only for the random parts). `field` is the whole-field, stain-jittered preprocessing of the previous study. References: ResNet-50 + two XGBoost models (Lang; their settings are unpublished, so the ZIP's are used), the same XGBoost pair on UNI2-h and UNI2-h + CONCH features, and the two-step SVMs.

**What validation decides.** Epochs (5, 10, 20, 30) inside each split by exact validation accuracy, for the mean of two seeds. Then, for UNI2-h and for UNI2-h + CONCH separately, one variant by mean validation five-category accuracy over the ten splits. Variants: preprocessing, technique (none, non-local, spatial sequence, global context), hybrid head (concat, sslvl), clean photo or the mean over five versions of the same photo, the SVM, and the mean of the SVM with the four technique heads. Gate 0.5 throughout.

**What test reports.** Mean over ten splits of image accuracy (Lang's definition) for the two chosen models and all references: five-category, binary, malignant subtype recall, macro F1. Splits overlap and these photos appeared in earlier studies, so this is development evidence.
