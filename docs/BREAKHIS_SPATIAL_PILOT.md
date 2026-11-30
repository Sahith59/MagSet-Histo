# A whole field and four tissue regions for dual-step classification

The fixed center-feature hybrids failed their two-fold development screen. This follow-up tests whether small regions inside a **single microscope photo** help identify malignant tissue types. The labels, registration and inputs are fixed before examining these spatial models' predictions.

![Dual-step spatial hybrid architecture](../outputs/hybrid-image/architecture.png)

## Pilot and controls

Use the previously declared 5,111 training-only fields from split 0 with decoded-image components and related stems kept together. Assign four folds by the same deterministic per-class greedy rule. Every eligible field is scored once. Two folds have lobular validation examples. Pool the four folds for class-level estimates.

Keep the entire photo inside a white square canvas and take four square detail crops from its corners. A 700 by 460 field gives four 350 by 350 crops. UNI2-h and the preprojection CONCH visual encoder extract five descriptors per reader. In each stage, fit the coordinate means and scales for global and local descriptors independently, normalize each row and concatenate the two reader blocks at equal initial scale. Learn a global linear map and a shared local map. Pool the four local logits for each class by log-mean-exp at temperature one. Average global and pooled local logits, add bias, then take a softmax. The model learns different weights for each encoder, stage and class. The benign/malignant stage fits all training fields; the four-way stage fits only malignant training fields. The threshold is 0.5. Use the same fixed weighted per-field cross-entropy, C = 10 L2 penalty and zero initialization across variants. The optimizer is full-batch L-BFGS (maximum 120 iterations). The five image views together supply one training example.

Compare with single-reader spatial controls, a two-reader whole-field-only control, a two-reader center-only control and the original native fixed-blend and UNI-only center probes refitted on these four folds. Save model states, role assignments, per-field probabilities and convergence traces. A new supplemental comparison refits the two notebook reference architectures for context on those same four folds, with tuning strictly inside each fitting group. It does not select a candidate. If a sole remaining training stem supplies a label, an inner fit for the reference may lack that class. Record the class support. Every actual scored outer pilot model has all five training labels.

## One decision for the larger comparison

The spatial hybrid must exceed the stronger spatial single reader by at least one absolute five-category point (52 extra correct answers), with no loss in pooled macro F1 or pooled binary accuracy. Require a positive exact gain in at least two of the four folds, nonnegative mean exact change with stems equally weighted, and higher pooled exact accuracy than both the center-only UNI probe and its fixed hybrid. Relative to the spatial UNI control, binary accuracy must also be within one point and malignant sensitivity within two points. The reference for strongest single is higher pooled five-category accuracy with UNI2-h winning a tie. Single-reader and historical controls have their own recorded results. The progression criterion selects only the one prespecified two-reader spatial model.

A pass leads to one fixed ten-split comparison on the original held-out images, after excluding training images linked by stem or decoded pixel identity to the test role. Refit SSL-VL and the UNI2-h linear notebook model on those same fitting images using grouped inner folds and fold-local scaling. A failure closes this spatial candidate for the larger benchmark. Pilot results describe development cases and include repeated use of a development split. A research performance claim requires new independently grouped rare cases.

[Architecture PDF](../outputs/hybrid-image/architecture.pdf) · [Research sources](BREAKHIS_HYBRID_RESEARCH.md) · [First pilot](BREAKHIS_HYBRID_PILOT.md)
