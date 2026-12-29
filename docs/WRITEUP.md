## 1. Problem and who pays

Malaysian shelters and rescuers need funds for vet bills, food, surgery and spay/neuter. Three problems reduce what reaches the animals:

- Rescuers cannot easily tell which campaign changes are worth their time.
- Donation pages show one fixed ask, though new and regular donors respond differently.
- Community reward schemes attract bot farms.

Fur Circle addresses all three with small classical models running in the visitor's browser. The bundled models are served with the static demo on Cloudflare Pages and need no ML server or paid API. It is not affiliated with or endorsed by PetFinder.my.

- **Donors** give to campaigns they care about; donor match suggests an amount.
- **Community sponsors** (pet brands, local businesses) fund a pool released for everyday supporter actions. The bot filter protects that spend.
- **Supporters** may buy a premium Story Card (RM 6), a digital keepsake following one animal, which funds that animal's campaign.

Willingness to pay has not been measured. Sponsor and premium revenue are hypotheses for a pilot.

## 2. How money reaches PetFinder.my, shelters and rescuers

1. A donor gives to a campaign. After payment fees, the gift goes to the shelter, rescuer, or PetFinder.my if it hosts the campaign.
2. A supporter completes a community action. If the bot filter scores it as human and the daily cap is not reached, RM 0.50 of sponsor credit is unlocked from the campaign's sponsor pool for that campaign.
3. A story card purchase, after fees, goes to the campaign of the animal on the card.

Fur Circle takes no platform cut.

## 3. Simulated payment and sponsor hooks

All demo money flows are simulated: gifts, the RM 50 sponsor pool, RM 0.50 paw credits and the RM 6 story card are page ledger entries with no checkout. Campaigns, animals and names are invented. No personal data is collected. Judges need no login.

## 4. Data science and ML validation

Five models support the product: two trained on real starter data provided by PetFinder.my, and three on synthetic logs. The official data has no donation, ask or bot logs. Each synthetic model used an 80/20 stratified split (seed 20261225) and 5-fold cross-validation, comparing prior, logistic, exportable gradient-boosted and sklearn HistGradientBoosting models.

| Synthetic model | CV ROC-AUC | Holdout ROC-AUC | Holdout Brier | Bayes ceiling |
|---|---|---|---|---|
| Campaign success | 0.7222 | 0.7012 | 0.2117 | 0.7328 |
| Donor conversion | 0.7433 | 0.7357 | 0.0843 | 0.7547 |
| Bot filter | 0.8779 | 0.8851 | 0.0293 | n/a |

Synthetic data: 6,000 campaigns, 40,000 donor sessions, 30,000 engagement events. Both outcome models approach the generator's Bayes ceiling. The notebook adds calibration, permutation importance and error slices. The browser engine matches Python on 300 rows per model within 1.1e-7.

**Real data.** We used 14,993 adoption profiles and 9,912 Pawpularity photos. Listing priority predicts slow adoption: adoption only after 31+ days or none within 100 days (49.7% of profiles). Splits are grouped by rescuer, and preprocessing is refit inside each CV fold.

| Real-data model | CV ROC-AUC | Holdout ROC-AUC | Holdout Brier |
|---|---|---|---|
| Listing priority | 0.6793 | 0.7153 | 0.2157 |
| Photo appeal | 0.5334 | 0.5165 | 0.2309 |

On the 2,997-pet holdout, observed slow adoption rises from 26.0% in the lowest predicted quintile to 77.8% in the highest, and non-adoption within 100 days rises from 9.0% to 60.7%. This can guide which listings get extra help. **Photo appeal is weak**, barely better than chance, and supports no fundraising decision.

**Additional validation (Dec 28, 2026).** On the same splits, listing priority beats a majority baseline (CV ROC-AUC 0.5000) and age-only logistic regression (CV 0.6001, holdout 0.6300). Adding first-photo metadata and training-fold rescuer listing counts lowered CV ROC-AUC from 0.6793 to 0.6746; the holdout gain (0.7153 to 0.7170) had a 95% confidence interval for the difference of −0.0064 to +0.0096, so we kept the deployed model. Rescuer counts are zero for every held-out rescuer under grouped splits. First-photo metadata alone gained only 0.0010 in CV.

Probabilities are compressed toward the middle. Observed slow adoption rises from 22.3% to 84.7% across risk deciles; in the top decile the model predicts 0.779. Holdout calibration error is 0.0337. Dogs rank better than cats (ROC-AUC 0.726 vs 0.684). Listings without photos (n = 60) are under-predicted (0.689 vs 0.750 observed). The most confident false positives were mostly older mixed-breed dogs; the most confident false negatives were mostly young cats. Use these scores to rank listings until recalibrated.

**Ask optimization (synthetic).** For 8,000 holdout donor sessions, the donor model picks the ask in RM [10, 20, 30, 50, 100, 200] maximizing ask × P(donate | session, ask), valued with the generator's true probabilities and assuming the donor pays exactly the ask.

| Policy | Expected RM per 1,000 synthetic sessions |
|---|---|
| ML-personalized | 2,961.46 |
| Static RM 30 | 1,701.40 |
| Static RM 50 | 1,931.61 |
| Static RM 200 (best fixed ask) | 2,878.56 |

Personalization improves on fixed RM 30 by 74.06% (95% CI 71.98% to 76.12%), but on fixed RM 200 by only 2.88% (CI 2.40% to 3.37%). RM 200 is outside the training asks (RM 5–100).

**Bot filter (synthetic).** An action is credited only if its bot score is below 0.5. Daily caps, review and block bands, and the pool limit add protection. On 6,000 holdout events, against the generator's true bot status, precision and recall are 1.000 with no false positives. Against observed labels, which include about 3% noise, ROC-AUC is 0.8851.

## 5. Monthly operating cost versus expected funds raised

The 201.4 KB model bundle runs client-side, so inference costs USD 0.00. Free-tier static hosting costs USD 0.00 per month. As a sensitivity check, a paid plan at 100,000 users is assumed to cost USD 5.00 per month; this is not a quote. No third-party AI services are used.

Payment fees blend 70% FPX (RM 1.00–1.50 flat) and 30% card (about 3% + RM 1.00). Exchange rate assumed: 4.20 MYR per USD.

Synthetic economics per 1,000 active users, per month, under assumed activity rates:

| Synthetic scenario | Gross RM | Payment fees RM | Hosting + inference RM | Net RM | Net USD |
|---|---|---|---|---|---|
| Conservative | 4,821.46 | 110.64 | 0.00 | 4,710.82 | 1,121.62 |
| Base | 10,602.92 | 233.57 | 0.00 | 10,369.36 | 2,468.89 |
| High engagement | 19,705.85 | 467.13 | 0.00 | 19,238.72 | 4,580.65 |

Gross includes donations, story cards and sponsor credit. These are synthetic projections, not measured revenue.

## 6. Limitations

- Campaign, donor, ask and bot results and all economics are **synthetic**. They show recovery of designed patterns, not real fundraising lift. Real adoption data measures adoption speed, not donations.
- Synthetic bots separate cleanly from humans; real bot farms adapt, so real performance will be lower.
- The ask evaluation assumes gift equals ask; synthetic gifts were 0.5×, 1× or 2× the ask.
- Coach tips are model associations, not causal effects. Real donation logs from a pilot are needed to retrain and recalibrate.

## 7. Track and project links

Submitted to the **Main Track**.

- Live demo: [Fur Circle](https://fur-circle-demo.pages.dev/)
- Kaggle notebook: [Fur Circle submission notebook]({{KAGGLE_NOTEBOOK_URL}})
- GitHub repository: [Fur Circle source code]({{GITHUB_REPO_URL}})
- Demo video (2:41): [YouTube walkthrough]({{YOUTUBE_URL}})

Data credit: PetFinder.my Adoption Prediction and Pawpularity starter datasets on Kaggle. AI coding assistants were used during development.
