# What the earlier case-first model scores on the same images

On the same 5,111 held-out development photos, the earlier case-first UNI2-h architecture, refitted at its original selected epoch, reached **59.28% five-category accuracy and 84.68% binary accuracy** when given one photo and its acquisition zoom. Native H1, the UNI2-h + CONCH field classifier, reached **69.87% and 93.41%** on the identical photos. Using every photo from each case improved both systems. With all four magnifications, case-first got 35 of 53 exact diagnoses and H1 got 40 of 53. [Frozen protocol](BREAKHIS_CASE_UNIT_PROTOCOL.md) · [Score counts](../outputs/hybrid-image/case-first-photo-comparison.csv)

| Held-out prediction and weighting | Case-first five-category | H1 five-category | Case-first binary | H1 binary |
| --- | ---: | ---: | ---: | ---: |
| One photo, each photo weighted equally | 3,030/5,111 (59.28%) | 3,571/5,111 (69.87%) | 4,328/5,111 (84.68%) | 4,774/5,111 (93.41%) |
| One photo, each case and zoom weighted equally | 58.62% | 71.49% | 83.81% | 92.22% |
| All four zooms, one answer per case | 35/53 (66.04%) | 40/53 (75.47%) | 46/53 (86.79%) | 51/53 (96.23%) |
| All 15 available-zoom subsets, one answer per case and subset | 510/795 (64.15%) | 595/795 (74.84%) | 679/795 (85.41%) | 757/795 (95.22%) |

The historical **82.92% five-category and 96.25% binary** scores remain the original model's observed result on 16 reused benchmark cases, with 199 and 231 correct decisions across 240 case/zoom conditions. In the comparison above, the case-first architecture learned new weights on four training folds and used the current native UNI2-h descriptors. The 53 raw filename identifiers belong to 47 conservative specimen groups. None crossed between fitting and evaluation within a fold. The original case-first model was trained on case bags. Its single-photo result here measures the fixed extension that supplies only one field in its acquired zoom slot. [Earlier benchmark and original model](BREAKHIS_WIDER_FIELD.md)

For H1's case answer, the four subtype scores and the malignancy score were averaged within zoom and then across the included zooms before applying the decision rule. The case-first model averaged descriptors within zoom and learned from cases. Because both representation and training differed between systems, the score differences describe the two complete systems. Repeated fields and zoom masks remain dependent, and this explanatory development study did not participate in candidate selection. [Implementation](../scripts/compare_casefirst_on_photo_roles.py)

All four saved checkpoints reproduced the original computed predictions exactly on reload. A separate local reconstruction using the frozen native development descriptors, checkpoint arrays and NumPy/SciPy rebuilt every training normalizer, all 5,111 single-photo labels and all 795 case/mask labels. Its maximum absolute logit difference from the original PyTorch computation was 0.00000189. Independent pooling also reproduced all 795 H1 case/mask labels and all eight reporting rows. [Verification record](../outputs/hybrid-image/case-first-photo-verification.json)
