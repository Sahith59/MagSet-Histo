# Can the BreakHis hybrid reach 85%?

On four grouped development folds, the best UNI2-h + CONCH image hybrid got **3,571 of 5,111 five-category diagnoses right (69.87%)**. It got **4,774 of 5,111 benign/malignant decisions right (93.41%)**. The two scores count the same photographs. Each photo received one prediction from a model trained on different specimen groups. With thousands of photos from just 47 groups, a new independent cohort is still needed to estimate how the model will perform on new specimens. [Matched results](BREAKHIS_DUAL_HYBRID_RESULTS.md)

## What goes in and what comes out

One microscope photo at 40×, 100×, 200× or 400× goes to two frozen readers. UNI2-h reads a 224-pixel center view and CONCH reads its native 448-pixel center view. Each reader gives a score for malignancy and four scores for the cancer type. In training, the malignancy classifier sees all fitting images and the subtype classifier sees only malignant fitting images. At prediction time the two malignancy scores are combined with weights of 80% UNI2-h and 20% CONCH. A result below 0.5 returns **benign**. Otherwise the subtype scores are combined with weights of 65% UNI2-h and 35% CONCH, and the highest score supplies **ductal, lobular, mucinous or papillary**. The model reads pixels and needs no diagnosis, filename convention or magnification label from the caller. [Architecture diagram](../outputs/hybrid-image/native-architecture.pdf)

The earlier capstone UNI2-h grouped several photos from a case and scored **82.92% / 96.25%** on a reused 16-case benchmark. Its prediction unit and data split differ from this single-photo hybrid. [Case-level evidence](BREAKHIS_MODEL_COMPARISON.md)

## Which decision needs to improve?

| True image class | Correct final answers | Most common wrong answer |
| --- | ---: | --- |
| Benign | 1,047 / 1,209 | Ductal, 71 times |
| Ductal | 2,207 / 2,434 | Mucinous, 108 times |
| Lobular | 1 / 429 | Ductal, 404 times |
| Mucinous | 233 / 618 | Ductal, 267 times |
| Papillary | 83 / 421 | Ductal, 213 times |

Of 1,540 wrong final answers, 337 had a wrong first decision. The other **1,203 recognized malignancy and then picked the wrong subtype**. Reaching 85% on these same images would take 4,345 correct answers, a net gain of **774**. Even with a perfect first decision, the current subtype scores would yield only 3,838 correct (75.09%). For the binary goal alone, exceeding 96% needs 133 additional correct decisions. Exceeding 97% needs 184. [Error counts](../outputs/hybrid-image/native-h1-error-counts-by-class.csv) · [Target arithmetic](../outputs/hybrid-image/native-h1-error-budget.csv)

We also checked every possible way to weight the two readers’ **existing probability scores**. We let each image use separate weights for the first and second decisions and allowed the answer key to choose the best weights. Even with that advantage, at most **3,881 photos (75.93%)** could get the right diagnosis, and **4,881 (95.50%)** could get the right binary decision with the registered 0.5 gate. Only 10 of the 429 lobular photos could have lobular as the top subtype under any blend. These are mathematical ceilings for that particular form of reweighting on these fields. Learning a different classifier from the image features can change its predictions. [Bound and class breakdown](../outputs/hybrid-image/native-h1-convex-fusion-bound.json) · [Calculation](../scripts/bound_native_hybrid_fusion.py)

## How to check or use the implementation

The project now has one command that accepts unlabeled image files. Use trusted locally generated classifier weights and the two approved, pinned encoder files in the project's training environment. The raw-image reader verifies each pretrained weight file against its SHA-256 digest. Each output row gives the binary decision, final class, malignancy probability and four subtype probabilities conditional on malignancy. [Prediction command](../scripts/predict_native_hybrid.py) · [Reproduction program](../scripts/replay_native_hybrid.py)

```sh
PYTHONPATH=. python scripts/predict_native_hybrid.py \
  --checkpoint "$H1_CHECKPOINT" --uni-weights "$UNI2_WEIGHTS" \
  --conch-weights "$CONCH_WEIGHTS" microscope-field.png
```

The original four-fold run saved the predictions but omitted the fitted hybrid classifiers. We reconstructed four checkpoints with the archived fitting rows, code recipe and original feature caches. Every saved probability and every decision reproduced exactly. A fifth checkpoint uses all 5,111 development photos for future inference. The four-fold score describes **held-out predictions from the four fold checkpoints**. Accuracy for the fifth checkpoint on independent data is unknown.

| Replay from the 5,111 original PNGs | Changed binary decisions | Changed final diagnoses | Largest absolute change in a reported stage probability |
| --- | ---: | ---: | ---: |
| Original hardware for each reader, original batch sizes | 0 | 0 | 0 |
| Both readers on one A100, original batch sizes | 0 | 0 | 0.00197034 |
| Both readers on one A100, one image at a time | 0 | 0 | 0.00075172 |

The checks also verified the file hashes of all 5,111 photos. The prediction command read neutral filenames, preserved their input order and returned the same scores after a rename at a fixed batch position. The first test compared duplicate photos at different batch positions and failed an exact floating-point comparison. Rechecking those positions measured a malignancy-probability difference of about seven quintillionths, with identical labels. All 559 repository tests passed. [Cluster receipts and checkpoint hashes](../outputs/hybrid-image/native-h1-raw-verification.json)

## Next study

The subsequent comparison of four new dual-step hybrids and their single-reader controls is complete. The project also refitted the historical case-first architecture on this same development population. [Results and matched historical comparison](BREAKHIS_SUBTYPE_CHALLENGE_RESULTS.md)

1. **Check what one field can show.** A private, blinded packet has 40 development photos from 10 specimen groups, eight per final class. All four microscope zooms are represented for each group. For each photo a breast pathologist first records the evidence and whether they can identify a type from the full image. They then record whether the evidence survives each encoder's actual center crop. The blank form includes an indeterminate option. The packet is for diagnosis of errors. It contains previously used development material.
2. **Let the finding determine the change.** If repeated cues are visible in the full image and persist in the center crops, collect more independent, confirmed lobular, mucinous and papillary specimens alongside ductal controls. Use them to retrain the malignant subtype classifier of the hybrid. If cues repeatedly fall outside the center, test a region marked by the reviewer against the current crop on the same development split. If a field lacks enough information, obtain field-level annotations or investigate a separate multi-photo case task. The current 429 lobular development images come from only two specimen groups.
3. **Measure improvement on new cases.** Keep related photos, zooms and duplicates together. Before evaluating, freeze the class definitions, model, routing threshold and how scores are counted. Compare both models on the same independent fields, with five-category accuracy, binary accuracy, per-class recall, macro F1 and uncertainty grouped by specimen. Also report which cases each model improves or harms. The first step can proceed now using the prepared review packet.
