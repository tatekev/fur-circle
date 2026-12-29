# Listing-priority validation: baselines, challenger ablation, error analysis (Dec 28, 2026)

Real official PetFinder.my Adoption Prediction data (14,993 profiles). Target: slow_adoption = 1 if AdoptionSpeed >= 3 (adopted after 31-90 days, or not adopted within 100 days). Local analysis only; the deployed bundle, demo and live site were not changed.

Rows 14993, development 11996, holdout 2997, rescuers 5595, positive rate 0.497, seed 20261225.  
Split: StratifiedGroupKFold(5, shuffle, seed) by RescuerID; fold 0 held out (same as train_official.py); CV = same splitter on development rows; rescuer overlap dev/holdout = 0.  
Champion refit reproduces the deployed bundle's recorded holdout ROC-AUC (0.7153): True.

Reproduce: run extract_first_photo.py, then validate_listing_priority.py, then render_md.py (all in ml/validation_2026_12_28/, with .venv/bin/python).

## 1. Baselines, champion and challenger (same rescuer-grouped splits)

| Model | Features | CV ROC-AUC (mean ± sd) | CV PR-AUC | Holdout ROC-AUC | Holdout PR-AUC | Holdout Brier | Holdout ECE |
|---|---|---|---|---|---|---|---|
| Majority / prior baseline | none (constant = training positive rate) | 0.5000 ± 0.0000 | 0.4971 | 0.5000 | 0.4982 | 0.2500 | 0.0011 |
| Age-only logistic regression | Age | 0.6001 ± 0.0110 | 0.5644 | 0.6300 | 0.5879 | 0.2469 | 0.0865 |
| log(1+Age)-only logistic regression | log_age | 0.6001 ± 0.0110 | 0.5644 | 0.6300 | 0.5879 | 0.2409 | 0.0650 |
| PhotoAmt-only logistic regression | PhotoAmt | 0.4734 ± 0.0175 | 0.4919 | 0.4788 | 0.4909 | 0.2500 | 0.0222 |
| Champion features, logistic regression | deployed feature set | 0.6627 ± 0.0273 | 0.6453 | 0.6943 | 0.6792 | 0.2239 | 0.0281 |
| **Champion (deployed)**: exportable numpy GBDT | deployed feature set | 0.6793 ± 0.0250 | 0.6759 | 0.7153 | 0.7114 | 0.2157 | 0.0337 |
| Challenger: exportable numpy GBDT | champion + first-photo metadata + rescuer count | 0.6746 ± 0.0280 | 0.6734 | 0.7170 | 0.7126 | 0.2196 | 0.0655 |
| Challenger: logistic regression | champion + first-photo metadata + rescuer count | 0.6700 ± 0.0294 | 0.6542 | 0.7036 | 0.6849 | 0.2295 | 0.0885 |
| Ablation: champion + first-photo metadata, GBDT | champion + first-photo metadata | 0.6803 ± 0.0221 | 0.6772 | 0.7198 | 0.7164 | 0.2143 | 0.0323 |
| Ablation: champion + rescuer count, GBDT | champion + rescuer count | 0.6752 ± 0.0325 | 0.6732 | 0.7146 | 0.7119 | 0.2204 | 0.0626 |

Majority-class holdout accuracy: 0.5018. The prior baseline has ROC-AUC 0.5 by construction. Age alone reaches holdout ROC-AUC 0.6300; PhotoAmt alone reaches 0.4788, below 0.5, so on unseen rescuers the PhotoAmt-only ranking is slightly reversed.

## 2. Challenger definition and result

The deployed champion already uses description length (desc_words, desc_chars), sentiment score, magnitude and sentence count from train_sentiment, and image-metadata summaries averaged over all of a pet's photos (meta_top_label_score, meta_second_label_score, meta_label_count, meta_crop_conf, meta_brightness). The challenger therefore adds what the champion does not have:

- **First-photo metadata** (train_metadata PetID-1.json, present for 97.7% of profiles): label count, top / second / mean label score, top-label group (labels with >= 50 pets, else 'other'), flags for kitten/puppy, human and cage labels, crop confidence, number of dominant colours, brightness and saturation of the dominant colour, dominant-colour pixel fraction and score, top-3 colour pixel fraction.
- **Rescuer listing count** computed only from the training part of each fold (plus log1p and a seen-in-train flag).

Both challenger learners (logistic regression and the exportable numpy GBDT) are cheap and use only the bundle format the browser engine already runs.

| Comparison vs champion | CV AUC diff | Champion CV sd | Beats champion by > CV sd | Folds won (of 5) | Holdout AUC diff | Holdout rescuer-bootstrap 95% CI of diff |
|---|---|---|---|---|---|---|
| Challenger: exportable numpy GBDT | -0.0047 | 0.0250 | False | 1 | +0.0017 | [-0.0064, +0.0096] |
| Challenger: logistic regression | -0.0093 | 0.0250 | False | 1 | -0.0117 | [-0.0252, +0.0019] |
| Ablation: champion + first-photo metadata, GBDT | +0.0010 | 0.0250 | False | 2 | +0.0044 | [-0.0011, +0.0101] |
| Ablation: champion + rescuer count, GBDT | -0.0041 | 0.0250 | False | 2 | -0.0007 | [-0.0069, +0.0060] |

**Rescuer listing count is unusable under rescuer-grouped validation.** Because no rescuer is shared between training and validation, the share of validation rows whose rescuer was seen in training is 0.0 in every CV fold ([0.0, 0.0, 0.0, 0.0, 0.0]), and 0.0 on the holdout. The feature is constant (0) for every evaluated row, and its permutation importance is 0. It only adds noise through the training rows.

**Decision: keep the champion.** The GBDT challenger changes CV ROC-AUC by -0.0047 (champion CV sd 0.0250) and wins 1 of 5 folds; the logistic challenger is also below the champion in CV. The best variant, champion + first-photo metadata without the rescuer count, gains only +0.0010 in CV (holdout +0.0044, bootstrap CI [-0.0011, +0.0101]), far short of the 'more than one CV sd' adoption bar. The challenger is recorded here as an ablation; the notebook, bundle and demo keep the champion.

Browser export: the challenger features are plain numeric/one-hot columns, so a logistic or numpy-GBDT challenger could be exported in the existing bundle format. It was not exported because it was not adopted. First-photo metadata would also require the Google Vision metadata to be available client-side, which the demo does not compute.

Challenger (GBDT) holdout permutation importance, added features only (ROC-AUC drop):

- fp_top_label_score: +0.0048 ± 0.0023
- fp_second_label_score: +0.0024 ± 0.0015
- fp_has_kitten_puppy_label: +0.0016 ± 0.0005
- fp_mean_label_score: +0.0009 ± 0.0014
- fp_brightness: +0.0008 ± 0.0006
- fp_top_label_grp=dog like mammal: +0.0002 ± 0.0007
- fp_dom_color_pixel_fraction: +0.0002 ± 0.0005
- fp_label_count: +0.0001 ± 0.0001

## 3. Error analysis of the deployed champion (rescuer-grouped holdout, n = 2997)

### Calibration by decile (holdout ECE 0.0337)

| Decile | n | predicted range | mean predicted | observed rate | observed − predicted |
|---|---|---|---|---|---|
| 1 | 300 | 0.102–0.300 | 0.257 | 0.223 | -0.034 |
| 2 | 300 | 0.301–0.355 | 0.328 | 0.297 | -0.031 |
| 3 | 299 | 0.355–0.397 | 0.376 | 0.371 | -0.005 |
| 4 | 300 | 0.397–0.440 | 0.420 | 0.377 | -0.043 |
| 5 | 300 | 0.441–0.484 | 0.463 | 0.410 | -0.053 |
| 6 | 299 | 0.484–0.530 | 0.506 | 0.505 | -0.001 |
| 7 | 300 | 0.530–0.583 | 0.556 | 0.580 | +0.024 |
| 8 | 299 | 0.584–0.644 | 0.611 | 0.662 | +0.051 |
| 9 | 300 | 0.644–0.727 | 0.682 | 0.710 | +0.028 |
| 10 | 300 | 0.727–0.900 | 0.779 | 0.847 | +0.067 |

### Slices

| Slice | n | base rate | mean predicted | ROC-AUC | Brier | ECE |
|---|---|---|---|---|---|---|
| species = Dog | 1417 | 0.574 | 0.554 | 0.726 | 0.209 | 0.046 |
| species = Cat | 1580 | 0.430 | 0.447 | 0.684 | 0.221 | 0.036 |
| PhotoAmt = 0 | 60 | 0.750 | 0.689 | 0.714 | 0.176 | 0.154 |
| PhotoAmt > 0 | 2937 | 0.493 | 0.494 | 0.712 | 0.216 | 0.034 |
| Fee = 0 | 2508 | 0.501 | 0.498 | 0.718 | 0.215 | 0.035 |
| Fee > 0 | 489 | 0.485 | 0.498 | 0.702 | 0.219 | 0.067 |

### Errors at threshold 0.5 (accuracy 0.6633)

Counts: true positive 939, false positive 455, true negative 1049, false negative 554.

| Group | median Age (months) | share dog | share Sterilized = No | share Breed1 = Mixed Breed (307) | share Quantity > 1 | median desc words | mean predicted |
|---|---|---|---|---|---|---|---|
| true positive | 8 | 0.620 | 0.398 | 0.538 | 0.271 | 43 | 0.653 |
| false positive | 6 | 0.516 | 0.468 | 0.369 | 0.290 | 47 | 0.606 |
| true negative | 2 | 0.352 | 0.834 | 0.207 | 0.204 | 49 | 0.367 |
| false negative | 2 | 0.417 | 0.857 | 0.267 | 0.236 | 53 | 0.394 |

**25 most confident false positives (predicted slow, adopted within 30 days).** Predicted range 0.769–0.870; share dog 0.96; median age 13 months; share not sterilized 0.04; share Quantity > 1: 0.24; median PhotoAmt 5; share free 0.76; top breeds: Mixed Breed 24, Domestic Short Hair 1; AdoptionSpeed counts: 1: 2, 2: 23.

**25 most confident false negatives (predicted fast, slow or not adopted).** Predicted range 0.158–0.264; share dog 0.12; median age 2 months; share not sterilized 0.96; share Quantity > 1: 0.20; median PhotoAmt 3; share free 0.88; top breeds: Domestic Short Hair 12, Tabby 2, Persian 2, Domestic Long Hair 2, Shih Tzu 2; AdoptionSpeed counts: 3: 16, 4: 9.

Errors are not driven by a few rescuers: the 10 holdout rescuers with the most errors account for 16.7% of errors and 15.7% of holdout rows (1203 holdout rescuers, 1009 errors). No rescuer IDs, pet names or descriptions are included in these outputs.

### Key findings

1. Ranking is sound but probabilities are compressed: observed slow-adoption rises from 0.223 (decile 1) to 0.847 (decile 10), while the model over-predicts in the lower deciles (decile 5 gap -0.053) and under-predicts at the top (decile 10 gap +0.067).
2. Species: dogs have a higher slow-adoption rate (0.574 vs 0.430) and are ranked better (ROC-AUC 0.726 vs 0.684).
3. Listings with no photo are rare (n = 60) but high risk (base rate 0.750); the model under-predicts them (mean 0.689, ECE 0.154).
4. Paid listings (Fee > 0, n = 489) are ranked slightly worse (ROC-AUC 0.702 vs 0.718) and are less calibrated (ECE 0.067 vs 0.035).
5. Confident false positives are mostly older mixed-breed dogs (share dog 0.96, median age 13 months); confident false negatives are mostly young pets (median age 2 months, share dog 0.12) that look like the fast-adopted young profile. False negatives otherwise resemble true negatives, so the listing fields alone do not separate them.

Figure: ml/artifacts/figures/validation-2026-12-28-calibration-and-comparison.png
