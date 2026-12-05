# Single-photo dual-step models with three attention techniques

Fixed on December 1, 2026, before any of these fits. The input is **one microscope photo**. The output is benign or malignant, then ductal, lobular, mucinous or papillary. Case averaging is retired as a reported method. The two final architectures are **UNI2-h** and **UNI2-h + CONCH**.

## Arms

Frozen encoders. UNI2-h reads the whole field (224 × 336) and supplies its CLS vector and patch tokens averaged 2 × 2 to an 8 × 12 grid. CONCH reads its native 448 view and supplies its pre-projection vector, its contrastive vector and patch tokens averaged to 7 × 7. Four stain-jittered and flipped versions of each training photo are cached. Prediction uses the clean photo only.

- **Techniques, on 256-channel token grids:** none, non-local attention, spatial sequence (one-step ConvLSTM gate), global context. Operations follow the three supplied notebooks.
- **uni:** UNI2-h CLS and pooled tokens, binary and four-way outputs.
- **concat:** the same outputs with the CONCH vector and pooled CONCH tokens added.
- **sslvl:** the supplied ZIP's head. Features project to CONCH space, mix with the contrastive vector (alpha 0.5), and score eight text-initialized prototypes (anchor 1.0, alignment 1.0).
- **References refitted on the same rows:** H1 and its UNI branch (logistic), two-step RBF SVM for both architectures, and logistic after specimen whitening (covariance of specimen means around their class mean, ridge 0.3 of its mean eigenvalue).
- **Final models, fixed here:** `final_uni` is the equal mean of SVM-UNI and the three uni technique arms. `final_hybrid` is the equal mean of SVM-joint and the three sslvl technique arms.

Training: AdamW, 3e-4, weight decay 0.05, cosine, batch 256, dropout 0.4, weights inverse square root of class and specimen count, equal binary and subtype losses. Epochs from {5, 10, 20, 30} by exact accuracy on three inner specimen folds of the training side, then two refit seeds averaged. Gate 0.5 for every arm.

## Protocols

1. **Primary:** the supplied ZIP's ten splits, with training groups linked to a test photo by stem or identical pixels removed. Report the mean of ten image accuracies.
2. **Second:** ten specimen-held-out folds over all 7,909 photos. Every photo is scored once.
3. **Notebook-style:** one 80/20 random photo split stratified by eight subtypes, seed 42. Photos of one specimen fall on both sides. This measures recognition of familiar specimens and is reported for comparison with the notebooks only.

Report every arm, macro F1, class recalls, and the score of "this arm's gate, then always ductal". The ZIP test photos were scored in earlier work, so all results are development evidence. No arm, threshold or protocol is selected on test results. Target: at least 80–85% five-category.

## Added after the first results

4. **`zipexact`, December 1.** The same arms and settings on the ZIP's own training rows, so they can be read beside its 14 methods. Added after seeing protocols 1 and 3. Related filename stems cross between training and test in these splits (3–7 per split). It replaces nothing above.
