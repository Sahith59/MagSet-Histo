# What the dual-step hybrid learned on BreakHis

**November 30, 2026.** The most accurate UNI2-h + CONCH hybrid in the four-fold development comparison was the center-image probability blend, at **69.87% five-category and 93.41% binary**. It correctly classified **166 more images by exact diagnosis** and **141 more by benign/malignant status** than the original SSL-VL architecture refitted on the same fields. The original had the higher macro F1, which gives each class equal weight. All three high-effort GPT-6.2 Astra reviewers recommended closing this round after the registered progression criteria failed. The requested **85% five-category and above 96% or 97% binary** combination remains open.

## The headline comparison

The trained native hybrid has since been reconstructed and replayed from the original pixels across all 5,111 development images. We also worked out exactly how much the existing reader probabilities permit the model to improve through reweighting. [Raw replay and route to 85%](BREAKHIS_NATIVE_HYBRID_READINESS.md)

Each row below scores the **same 5,111 microscope photos from 47 related-filename groups**, each held out once across four development folds. One photo can be 40×, 100×, 200× or 400×. Each prediction uses only that photo. The classes are benign, ductal, lobular, mucinous and papillary. The binary score gives credit for recognizing any malignant image even when the subtype is wrong.

| Method | Correct final diagnoses | Five-category accuracy | Binary accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Original notebook SSL-VL, refitted | 3,405 | 66.62% | 90.65% | 0.4893 |
| Original notebook UNI2-h linear, refitted | 3,496 | 68.40% | 93.56% | 0.4921 |
| Center UNI2-h, matched branch of the blend | 3,563 | 69.71% | 93.62% | 0.4783 |
| **Center UNI2-h + CONCH, weighted probabilities** | **3,571** | **69.87%** | **93.41%** | **0.4721** |
| UNI2-h + CONCH, learned whole-field and local weights | 3,527 | 69.01% | 93.09% | 0.4662 |
| UNI2-h alone on the same whole field and detail crops | 3,541 | 69.28% | 93.58% | 0.4669 |
| UNI2-h + BRFound, breast-pretrained alternative | 3,471 | 67.91% | 92.60% | 0.4359 |

The weighted blend gained **3.25 percentage points exact** and **2.76 points binary** over the old hybrid. Against its own UNI2-h-only branch, the same blend gained **8 exact diagnoses** and lost **11 binary decisions**. The larger improvement over the old notebook reflects several changes together, including the native features, heads, weighting and routing. Adding CONCH alone did little for overall accuracy on this sample. With 5,000 paired bootstrap samples of whole stems, the descriptive 95% intervals for the gains versus the old hybrid were **−0.56 to +7.27 points** exact and **−0.38 to +6.03 points** binary. Those intervals condition on the fitted predictions and reuse this development cohort. [All 12 matched methods](../outputs/hybrid-image/four-fold-scorecard.csv) · [Paired results and uncertainty](../outputs/hybrid-image/paired-development-changes.csv)

## How the most accurate hybrid works

![The tested center-field UNI2-h and CONCH architecture. Each encoder has a two-way gate and a four-type expert.](../outputs/hybrid-image/native-architecture.png)

Both frozen encoders read the same field. UNI2-h makes a 1,536-number description from its 224 px input. CONCH makes a 512-number description from its 448 px input, using the image features that precede its text-alignment projection. Each encoder has two small classifiers. The first learned from all training images and the second learned only from malignant images. The hybrid blends the malignancy probabilities with 80% weight on UNI2-h. If the result is below 0.5, it returns benign. Otherwise it blends the subtype probabilities with 65% weight on UNI2-h and chooses the most likely of four cancers. We fixed these weights before training. [Full-size architecture PDF](../outputs/hybrid-image/native-architecture.pdf) · [Training specification](BREAKHIS_HYBRID_PILOT.md)

## Where the model struggles

The weighted blend recognized **1 of 429 lobular fields**. The old SSL-VL refit recognized **28 of 429**. The spatial hybrid correctly marked all 429 as malignant, then called **414 ductal and 15 mucinous**. These were images from just **two specimen stems**. One stem supplied 103 images and the other 326. Clinical patient identities are unresolved.

The spatial model made **1,584** final-diagnosis errors. In **353**, it made the wrong benign/malignant decision. In the other **1,231**, it spotted malignancy and named the wrong type. If an oracle supplied the correct binary decision and its existing subtype scores stayed fixed, it would reach **74.25%**. At least **550 additional correct malignant subtype decisions** would still be needed for 85% on these same fields. This identifies which decision needs improvement.

The spatial model used one aspect-preserving overview and four fixed detail crops per field. Against its whole-field-only hybrid, the crops added 64 correct final diagnoses and 33 correct binary decisions. Its accuracy was lower than UNI2-h on the same five views. Three of four spatial-hybrid subtype fits reached the fixed 120-iteration limit. Their final maximum gradient magnitudes were below 0.000006, and saved predictions reproduced exactly after reloading the models. [Spatial architecture PDF](../outputs/hybrid-image/architecture.pdf) · [Spatial controls and progression rule](BREAKHIS_SPATIAL_PILOT.md)

## Which numbers can be reported together?

The old notebook’s **68.87% / 91.61% SSL-VL** and **69.20% / 93.78% UNI2-h** came from ten overlapping outer holdouts across the broader inventory. The current pilots used only **source split 0’s training side**. We removed fitting fields linked to its test images, kept every related stem together and checked exact RGB duplicates. The 7,909 input files contained 7,784 distinct decoded images; duplicate components did not connect additional stems. We refitted both notebook architectures on the four matched development roles with grouped inner selection and fold-local normalization. In some inner fitting folds a rare type had zero examples. All scored models had training examples for all five labels. The earlier capstone’s **82.92% / 96.25%** counted case decisions under multiple zoom combinations on a reused 16-case benchmark.

The first two-fold trial is also a separate measurement. The fixed blend scored 64.90% exact versus 65.54% for its UNI2-h branch, and the subtype-landmark variant scored 65.21% versus 65.45%. A four-fold fit uses more training stems per model. The difference between two-fold and four-fold accuracy therefore cannot be credited to architecture. All studies saved held-out probabilities and were independently recounted. None qualified for a new ten-split result. [Two-fold trial results](../outputs/hybrid-image/pilot-scores.csv) · [Historical ten-holdout results](../outputs/ssl-vl-dualstep/RESULTS.md)

## Newer models and the next experiment

- **BRFound** has a publicly released 768-dimensional breast pathology patch encoder. We checked every pretrained backbone tensor against the released checkpoint, matched the reference implementation on a probe, and trained a dual-step UNI2-h + BRFound classifier. It recognized **44.82%** of mucinous images, compared with 38.51% for its matched UNI2-h-only control, but papillary recall fell from 20.43% to 7.60% and five-category accuracy fell 1.68 points. Pretraining overlap at the specimen level remains unresolved. [Author implementation](https://github.com/wyh196646/BRFound) · [Author checkpoint](https://huggingface.co/Microgle/BRFound) · [Registered comparison](BREAKHIS_BREAST_READER_PILOT.md)
- **BRAVE** is a 2026 breast-specific candidate with a 224 px patch input. The authors describe evaluations across 82 cohorts. Their model card listed public weights as temporarily unavailable when checked. Its published endpoints differ from this BreakHis five-category test. [BRAVE paper](https://arxiv.org/abs/2605.08207) · [Author access status](https://huggingface.co/Innse76/BRAVE)
- **RudolfV 2-B**, released in 2026, is a compact patch encoder distilled from a larger pathology model. Its model card describes a general tile-classification input and an access application. A 2026 pathology benchmark found that the leading encoder varied by task. Each candidate needs a matched evaluation here before its published results can support a BreakHis accuracy claim. [RudolfV 2-B model card](https://huggingface.co/Aignostics/RudolfV-2-B) · [Foundation-model benchmark](https://www.nature.com/articles/s41467-026-76004-6)

The highest-value next step is **blinded pathology review of the two lobular groups and matched ductal examples**, followed by development and confirmation on additional independently sourced cases. A private blinded packet is ready with 32 original fields, their center inputs, their detail crops and a blank review sheet. It includes two lobular stems and two fold-matched ductal controls, with two images per magnification per stem. Images were selected deterministically without using the model’s predictions. The identifying answer key is stored separately. The reviewer can record whether differentiating morphology is visible, whether the labels agree with the underlying diagnosis, and which view contains the relevant tissue. The broader archive has four stems with lobular images. Only two were eligible in this development role. Two additional independent development stems would be the minimum to put one in each of four validation folds. A convincing confirmation study needs its own sample-size design and a genuinely new evaluation cohort.
