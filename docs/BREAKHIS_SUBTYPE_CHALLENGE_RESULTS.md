# What improved in the BreakHis dual-step models

**The highest single-photo result in this comparison was 71.16% five-category accuracy and 93.99% binary accuracy.** It came from UNI2-h alone with a nonlinear classifier at each step. The highest five-category accuracy from a UNI2-h + CONCH hybrid was **70.44%**, using the whole field and four detail crops. The two-reader model that improved both scores reached **70.22% / 93.54%**. None of the four new hybrids met the criteria registered before fitting, so the original two-reader model remains the project reference. Accuracy on a new collection of specimens is still unknown.

## The same single-photo exam

Every row below receives one field from BreakHis, at 40×, 100×, 200× or 400×. A correct five-category answer must be benign or the right malignant subtype. A correct binary answer needs only the benign/malignant decision. There were 5,111 fields from 47 linked specimen groups, held out in turn across the same four development folds. Macro F1 weights the five categories equally.

| Model | Five-category correct | Five-category accuracy | Binary correct | Binary accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original UNI2-h + CONCH reference | 3,571 | 69.87% | 4,774 | 93.41% | 0.4721 |
| Hybrid with a nonlinear subtype classifier, center view | 3,596 | 70.36% | 4,774 | 93.41% | 0.4537 |
| Hybrid that compares the photo with malignant training examples | 2,803 | 54.84% | 4,774 | 93.41% | 0.4926 |
| Hybrid with a nonlinear subtype classifier, whole field and details | 3,600 | **70.44%** | 4,774 | 93.41% | 0.4522 |
| Hybrid with nonlinear classifiers at both steps, center view | 3,589 | 70.22% | 4,781 | **93.54%** | 0.4583 |
| UNI2-h only, nonlinear classifiers at both steps | **3,637** | **71.16%** | **4,804** | **93.99%** | **0.4779** |

The first three new hybrids reuse the original binary decision for every image. Their exact changes measure what the subtype classifier added or lost. The whole-field hybrid gained 29 exact diagnoses, with a paired 95% interval for the accuracy change of −1.97 to +3.12 percentage points. Its matched UNI2-h-only subtype classifier got 3,623 exact answers. The hybrid that changed both steps gained 18 exact and seven binary decisions. The UNI2-h-only two-step control gained 66 exact and 30 binary decisions over the reference. Its descriptive 95% intervals were −1.13 to +4.04 points exact and −0.79 to +2.27 binary. These intervals resample whole specimen groups and condition on the fitted development predictions. [All 13 rows and class recalls](../outputs/hybrid-image/subtype-challenge/scores.csv) · [Paired comparisons](../outputs/hybrid-image/subtype-challenge/paired.csv)

## Why the 82.92% result was different

The earlier classifier received **photos from one case together**. UNI2-h described each field. We averaged those descriptions within each zoom, standardized the zooms using training cases, then averaged the available zooms. A small shared network used the result and four zoom-presence indicators to output one malignancy score and four cancer-type scores. It learned on 49 cases. Seventeen validation cases selected the checkpoint. On the separate, already reused 16-case benchmark, we tested 15 zoom combinations per case. It got **199/240 five-category decisions (82.92%)** and **231/240 binary decisions (96.25%)**. The 240 decisions came from 16 cases.

We also retrained the **earlier recipe** on today's four folds and compared it directly with the **original H1 hybrid**. This put both on the same photos and the same cases.

| What the model received | Earlier case-first recipe, five / binary | Original H1 hybrid, five / binary |
| --- | ---: | ---: |
| One photo at a time, 5,111 photos | 59.28% / 84.68% | **69.87% / 93.41%** |
| Every photo for a case, all four zooms, 53 case IDs | 66.04% / 86.79% | **75.47% / 96.23%** |
| Each of 15 zoom combinations per case, 795 decisions | 64.15% / 85.41% | **74.84% / 95.22%** |

For the one-photo check the earlier network received that photo and its zoom. H1 gained 842 exact diagnoses and lost 301 against the case-first refit, a net gain of 541 photos or 10.59 percentage points. The descriptive paired 95% interval was +3.21 to +19.01 points. At the case level H1 averaged its probabilities within zoom and then across available zooms. With all zooms it got 40 of 53 cases exactly right, compared with 35 for the case-first refit. The refit used different training and evaluation cases from the historical 82.92% benchmark. [Architecture and original checkpoint](BREAKHIS_CASE_VS_FIELD.md) · [Same-fold proof](BREAKHIS_CASE_UNIT_RESULTS.md) · [Paired uncertainty](../outputs/hybrid-image/subtype-challenge/case-recipe-paired.csv)

## What the trials tell us to fix

The retrieval specialist recognized **304 of 429 lobular photos**, up from **1 of 429** for H1. The gain appeared in both contributing groups, at 53/103 and 251/326. But it called **1,626** photos lobular. Only **18.70%** of those calls were correct, and **927** were ductal. Its correct ductal diagnoses fell from 2,207 to 1,102. The whole-field SVM made the opposite tradeoff. It recognized 2,314 ductal photos and zero lobular photos. A higher overall accuracy can hide that loss.

A further check let the answer key choose between the hard final labels already emitted by H1 and the four new joint hybrids for each photo. The correct label appeared among those options **4,234/5,111 times (82.84%)**. An 85% score would require 4,345 correct. That calculation applies only to choosing among those five existing answers. A future classifier can learn a different answer from the tissue. [Class confusion matrices and counts](../outputs/hybrid-image/subtype-challenge/decision-and-errors.json)

The next study should teach the classifier **what distinguishes a true lobular example from a ductal example that looks similar to it**. The existing blinded review packet already contains seven correct lobular retrieval calls and 12 false lobular calls. A breast pathologist can first mark the diagnostic evidence on the original photo and each encoder's crop. After that read, the project has a separate answer sheet for these disagreements. If the cues survive the crop, use independently verified rare-type examples alongside the confusing ductal cases to train and confirm a new subtype specialist. If a cue repeatedly falls outside the crop, a marked-region experiment can test that specific finding. The 429 lobular development photos come from just two specimen groups. The blinded findings are pending.

## How we checked leakage and reproducibility

The selection rule and settings were committed before fitting. Training and evaluation were separated by conservative specimen group, raw case ID, original file hash and decoded-pixel identity. Scalers, kernel scales, support vectors and retrieval examples came from fitting images only. No original split-0 test image received a new candidate prediction. We published all four hybrids and all eight matching reader controls. No candidate gained the required 52 exact diagnoses over H1 or beat its stronger matched control. [Registered plan](BREAKHIS_SUBTYPE_CHALLENGE_PLAN.md) · [Scores by fold](../outputs/hybrid-image/subtype-challenge/by-fold.csv)

The independent verifier rechecked the training memberships, fitted checkpoints and all 13 confusion matrices. A separate A100 run read **72 original held-out photos** covering all five classes and all four zooms. Across H1 and the four joint candidates, it reproduced all 360 binary decisions and all 360 final diagnoses using neutral filenames. [Raw-image verification](../outputs/hybrid-image/subtype-challenge/raw-verification.json) · [Raw inference program](../scripts/predict_rapid_hybrid.py)

## Runnable comparison

We also saved an optional UNI2-h-only two-step SVM for prospective use. It used the settings of the highest-accuracy single-reader control, fitting the binary stage on all 5,111 development fields and the subtype stage on the 3,902 malignant fields. Its raw-image command needs only the approved UNI2-h weights and the fitted SVM checkpoint. Eight development photos reproduced every saved gate and subtype decision through that command. The **71.16% / 93.99%** estimates belong to the four held development folds. The single all-development checkpoint has no independent accuracy estimate. [Inference and fitting code](../scripts/breakhis_uni_svm_control.py) · [Fitting and replay receipt](../outputs/hybrid-image/subtype-challenge/optional-uni-refit.json)
