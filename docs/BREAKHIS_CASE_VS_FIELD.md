# BreakHis accuracy for a case and for one photograph

The case-first UNI2-h model correctly identified the five-category diagnosis in **199 of 240 case-and-zoom decisions (82.92%)** on a reused 16-case benchmark. The native UNI2-h–CONCH hybrid, H1, correctly classified **3,571 of 5,111 individual photographs (69.87%)** in four development folds. The models received different amounts of tissue evidence and used different fitting and evaluation cases. A direct comparison is available for H1 by pooling its saved predictions on the same photographs. [Case benchmark](BREAKHIS_MODEL_COMPARISON.md) · [Image study](BREAKHIS_DUAL_HYBRID_RESULTS.md)

## How the case-first model earned 82.92%

The frozen UNI2-h reader converted the center of each field into 1,536 features. Within each case, the model first averaged all fields at each zoom. It standardized these four zoom vectors using training-case means and scales, gave each available zoom equal weight, normalized the result to length √1536 and appended four zoom-availability flags. A shared 1,540 → 32 → 5 classifier used GELU and 0.2 dropout. The first output routed a case to malignant at a score of zero or higher. The remaining four outputs ranked ductal, lobular, mucinous and papillary carcinoma. Fitting updated 49,477 classifier parameters. [Classifier and loss](../magset/shared_hierarchy.py) · [Encoder revision and weight digest](../configs/breakhis-shared-hierarchy-v1.json)

The model fit 49 provider cases (4,621 fields, 42 conservative specimen groups). Class-balanced binary loss used every case. Class-balanced subtype loss used malignant cases. Each loss contributed half. AdamW used seed 812, learning rate 0.001 and weight decay 0.01 for 40 full-batch updates. Validation macro F1, averaged over zoom combinations, selected update 10 from updates 10, 20, 30 and 40. [Training and checkpoint replay](SINGLE_MODEL_DUAL_STEP.md)

| Evaluation role | All 15 zoom subsets, exact five / binary | All four zooms together, exact five / binary |
| --- | --- | --- |
| Checkpoint selection, 17 cases in 15 groups, 1,584 fields | 193/255 (75.69%) / 229/255 (89.80%) | 13/17 (76.47%) / 15/17 (88.24%) |
| Reused benchmark, 16 cases in 13 groups, 1,704 fields | 199/240 (82.92%) / 231/240 (96.25%) | 13/16 (81.25%) / 15/16 (93.75%) |

The 15 subsets comprise four single zooms, six pairs, four triples and the all-four condition. Even a single-zoom decision uses every available field from that case at that zoom. Each case contributes 15 related decisions to the middle column and one to the last column. The archived predictions record cases and zoom masks. They provide no single-photo accuracy for that checkpoint. [Matched case comparison](BREAKHIS_MODEL_COMPARISON.md) · [All-four benchmark counts](BREAKHIS_WIDER_FIELD.md)

## What changes when the same image predictions are pooled?

H1 made one held-out prediction for each of 5,111 development fields. The fields covered 53 raw case identifiers in 47 conservative groups. Every case had a single reference category, appeared in one held-out fold and contained all four zooms. To produce one decision per case, we averaged H1’s malignancy and four conditional subtype probabilities within each zoom, then equally across zooms. The malignancy threshold stayed at 0.5. [Native H1 architecture](../outputs/hybrid-image/native-architecture.pdf) · [Reproduction script](../scripts/report_native_h1_development_pooling.py)

| H1 decision and weighting | Exact five | Binary |
| --- | ---: | ---: |
| Individual field, each field weighted equally | 3,571/5,111 (69.87%) | 4,774/5,111 (93.41%) |
| Individual field, mean accuracy per case | 71.55% | 92.29% |
| Individual field, equal weight per case and per zoom | 71.49% | 92.22% |
| One pooled decision per case, equal weight per case and per zoom | 40/53 (75.47%) | 51/53 (96.23%) |

With case and zoom weights matched, pooling increased observed exact accuracy by **3.99 percentage points** and binary accuracy by **4.01 points**. It still missed all three lobular case identifiers and all four papillary identifiers. The 53 cases came from the training side of historical split 0. This calculation used only saved development predictions. [Pooling results](../outputs/hybrid-image/native-h1-development-pooling.csv)

On the same individual fields, the original SSL–VL refit scored 66.62% exact and 90.65% binary, native UNI2-h alone scored 69.71% and 93.62%, the spatial UNI2-h–CONCH hybrid scored 69.01% and 93.09%, and UNI2-h–BRFound scored 67.91% and 92.60%. H1’s macro F1 was 0.4721, below the SSL–VL refit’s 0.4893. These paired results describe repeated development use. Performance on new patients remains unknown. [Four-fold field scorecard](../outputs/hybrid-image/four-fold-scorecard.csv)
