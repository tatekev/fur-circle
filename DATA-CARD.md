# Data card: Fur Circle v2

## Status: MIXED, real official PetFinder.my data + documented synthetic logs

The official Kaggle starter data for **petfinder-ai-fur-good** was downloaded on Dec 27, 2026, after the competition was joined and the rules accepted. It is the data PetFinder.my released for its two earlier Kaggle competitions. Nothing was scraped from the live PetFinder.my site.

| Component | Data | Status |
|---|---|---|
| Listing priority (adoption_priority) | Official Adoption Prediction starter data, 14,993 real profiles | **Real PetFinder.my data** |
| Photo appeal (photo_appeal) | Official Pawpularity starter data, 9,912 real photos | **Real PetFinder.my data** |
| Campaign success (campaign coach) | ml/synth.py synthetic campaigns | Synthetic |
| Donor conversion and ask personalization | ml/synth.py synthetic donor sessions | Synthetic |
| Bot filter | ml/synth.py synthetic engagement events | Synthetic |
| Unit-economics activity rates, FX, paid hosting | assumptions | Assumed |

The official starter data has **no fundraising campaign, donation, ask, donor clickstream or bot-farm logs**. The competition explicitly allows documented synthetic transaction logs for those flows, and they stay labeled synthetic.

## Official files (ml/data/official/)

Downloaded archive: petfinder-ai-fur-good.zip, 3,124,678,208 bytes (2.91 GiB). Extracted: 173,794 files, 3,521,179,627 bytes (3.52 GB). Every extracted file was checked against the archive CRC and size (0 mismatches), then the zip was deleted.

| Path | Files | Size | Contents |
|---|---|---|---|
| petfinder-adoption-prediction/train/train.csv | 1 | 6.7 MB | 14,993 profiles, 24 columns, target AdoptionSpeed |
| petfinder-adoption-prediction/test/test.csv | 1 | 1.6 MB | 3,972 unlabeled profiles, 23 columns |
| petfinder-adoption-prediction/test/sample_submission.csv | 1 | 48 KB | 3,972 rows |
| petfinder-adoption-prediction/*BreedLabels.csv (3 identical copies) | 3 | 7 KB each | 307 breeds |
| petfinder-adoption-prediction/*ColorLabels.csv (3 identical copies) | 3 | 88 B each | 7 colors |
| petfinder-adoption-prediction/*StateLabels.csv (3 identical copies) | 3 | 285 B each | 15 states |
| petfinder-adoption-prediction/train_images | 58,311 | 1,606 MB | profile photos |
| petfinder-adoption-prediction/test_images | 14,465 | 392 MB | profile photos |
| petfinder-adoption-prediction/train_metadata | 58,311 | 313 MB | Google Vision JSON per photo |
| petfinder-adoption-prediction/test_metadata | 14,465 | 77 MB | Google Vision JSON per photo |
| petfinder-adoption-prediction/train_sentiment | 14,442 | 68 MB | Google NLP sentiment JSON per description |
| petfinder-adoption-prediction/test_sentiment | 3,865 | 17 MB | Google NLP sentiment JSON per description |
| petfinder-pawpularity-score/train.csv | 1 | 595 KB | 9,912 photos, 12 binary flags + Pawpularity |
| petfinder-pawpularity-score/train | 9,912 | 1,040 MB | photos |
| petfinder-pawpularity-score/test.csv, test/, sample_submission.csv | 10 | < 0.1 MB | 8 unlabeled example rows |

**Adoption train columns:** Type, Name, Age, Breed1, Breed2, Gender, Color1, Color2, Color3, MaturitySize, FurLength, Vaccinated, Dewormed, Sterilized, Health, Quantity, Fee, State, RescuerID, VideoAmt, Description, PetID, PhotoAmt, AdoptionSpeed.

**Missing values (train):** Name 1,265; Description 13. Sentiment JSON is absent for 551 profiles; 341 profiles have no image metadata. Test: Name 414, Description 1.

**AdoptionSpeed:** 0 = adopted same day (410), 1 = 1-7 days (3,090), 2 = 8-30 days (4,037), 3 = 31-90 days (3,259), 4 = not adopted after 100 days (4,197). Slow adoption (3 or 4) is 49.7%.

**Pawpularity:** 12 flags (Subject Focus, Eyes, Face, Near, Action, Accessory, Group, Collage, Human, Occlusion, Info, Blur). Score min 1, median 33, mean 38.0, max 100. 36.0% are >= 40.

**Dates:** neither starter dataset has a listing-date column, so no date range is available.

Competition data is for competition use and is not redistributed. It stays local in ml/data/official/.

## Features used from the real data

Adoption: profile attributes available when the listing is published (species, age, breed, gender, colors, size, fur, vaccination, deworming, sterilization, health, quantity, fee, state, photos, video), description length, whether the pet is named, document sentiment score/magnitude, and aggregates of the Vision metadata (label scores, label count, crop confidence, brightness). AdoptionSpeed is used only as the target. RescuerID is used only to group the split, never as a feature.

Photo appeal: the 12 official composition flags only. The photos themselves are not modeled.

## Real-data results

Split for adoption: StratifiedGroupKFold by RescuerID. One fold (2,997 pets) is the holdout; rescuer overlap between development and holdout was checked and is 0. CV is 5-fold, grouped by rescuer, with preprocessing refit in each fold.

| Model | Chosen type | CV ROC-AUC | Holdout ROC-AUC | Holdout PR-AUC | Holdout Brier | Holdout ECE |
|---|---|---|---|---|---|---|
| adoption_priority | exportable gradient-boosted trees | 0.6793 ± 0.0250 | 0.7153 | 0.7114 | 0.2157 | 0.0337 |
| photo_appeal | exportable gradient-boosted trees | 0.5334 ± 0.0248 | 0.5165 | 0.3711 | 0.2309 | 0.0265 |

Adoption baselines, CV ROC-AUC: prior 0.5000, logistic regression 0.6627, sklearn HistGradientBoosting 0.6745. A 5-class AdoptionSpeed reference model scores quadratic weighted kappa 0.3709 on the same grouped holdout.

On the real holdout, the observed slow-adoption rate rises from 26.0% in the lowest predicted quintile to 77.8% in the highest. The share not adopted within 100 days rises from 9.0% to 60.7%.

**photo_appeal is weak.** The composition flags barely predict Pawpularity (holdout ROC-AUC 0.5165). It is reported honestly and is not used for any fundraising claim.

## Synthetic tables (unchanged)

| File | Rows | Unit | Target | Positive rate |
|---|---|---|---|---|
| ml/data/synthetic_campaigns.csv | 6,000 | Campaign launch | Reached funding goal within 30 days | 0.597 |
| ml/data/synthetic_donor_sessions.csv | 40,000 | Donor visit | Donated in this session | 0.100 |
| ml/data/synthetic_engagement_events.csv | 30,000 | Community action | Is bot | 0.116 |

| Model | Deployed type | Holdout ROC-AUC | Brier |
|---|---|---|---|
| Campaign success (synthetic) | logistic regression | 0.7012 | 0.2117 |
| Donor conversion (synthetic) | logistic regression | 0.7357 | 0.0843 |
| Bot filter (synthetic) | exportable gradient-boosted trees | 0.8851 | 0.0293 |

## Demo content

The open campaigns, animals, supporter names and progress bars in the demo are invented examples. Payments, sponsor pools and purchases are simulated. The listing-priority box on the Cost & trust tab scores the real-data adoption model. No personal data is collected, and nothing leaves the page.
