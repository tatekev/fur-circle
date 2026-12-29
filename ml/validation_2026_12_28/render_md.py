#!/usr/bin/env python3
"""Render ml/artifacts/validation-2026-12-28.md from validation-2026-12-28.json (numbers come only from the JSON)."""
import json
from pathlib import Path
ART = Path(__file__).resolve().parents[1] / "artifacts"
r = json.loads((ART / "validation-2026-12-28.json").read_text())
M, C, EA = r["models"], r["comparisons"], r["error_analysis"]
L = []
A = L.append
A("# Listing-priority validation: baselines, challenger ablation, error analysis (Dec 28, 2026)")
A("")
A("Real official PetFinder.my Adoption Prediction data (14,993 profiles). Target: slow_adoption = 1 if AdoptionSpeed >= 3 "
  "(adopted after 31-90 days, or not adopted within 100 days). Local analysis only; the deployed bundle, demo and live site were not changed.")
A("")
A(f"Rows {r['n_rows']}, development {r['n_dev']}, holdout {r['n_holdout']}, rescuers {r['n_rescuers']}, positive rate {r['positive_rate']:.3f}, seed {r['seed']}.  ")
A(f"Split: {r['split']}.  ")
A(f"Champion refit reproduces the deployed bundle's recorded holdout ROC-AUC ({r['deployed_bundle_holdout_roc_auc']:.4f}): "
  f"{r['champion_refit_matches_recorded_holdout']}.")
A("")
A("Reproduce: run extract_first_photo.py, then validate_listing_priority.py, then render_md.py (all in ml/validation_2026_12_28/, with .venv/bin/python).")
A("")
A("## 1. Baselines, champion and challenger (same rescuer-grouped splits)")
A("")
A("| Model | Features | CV ROC-AUC (mean ± sd) | CV PR-AUC | Holdout ROC-AUC | Holdout PR-AUC | Holdout Brier | Holdout ECE |")
A("|---|---|---|---|---|---|---|---|")
labels = {
 "majority_prior": ("Majority / prior baseline", "none (constant = training positive rate)"),
 "age_only_logistic": ("Age-only logistic regression", "Age"),
 "log_age_only_logistic": ("log(1+Age)-only logistic regression", "log_age"),
 "photoamt_only_logistic": ("PhotoAmt-only logistic regression", "PhotoAmt"),
 "champion_features_logistic": ("Champion features, logistic regression", "deployed feature set"),
 "champion_numpy_gbdt_exportable": ("**Champion (deployed)**: exportable numpy GBDT", "deployed feature set"),
 "challenger_numpy_gbdt": ("Challenger: exportable numpy GBDT", "champion + first-photo metadata + rescuer count"),
 "challenger_logistic": ("Challenger: logistic regression", "champion + first-photo metadata + rescuer count"),
 "ablation_champion_plus_first_photo_gbdt": ("Ablation: champion + first-photo metadata, GBDT", "champion + first-photo metadata"),
 "ablation_champion_plus_rescuer_count_gbdt": ("Ablation: champion + rescuer count, GBDT", "champion + rescuer count"),
}
for k, (nm, ft) in labels.items():
    m = M[k]; c = m["cv"]; h = m["holdout"]
    A(f"| {nm} | {ft} | {c['roc_auc']['mean']:.4f} ± {c['roc_auc']['std']:.4f} | {c['pr_auc']['mean']:.4f} | "
      f"{h['roc_auc']:.4f} | {h['pr_auc']:.4f} | {h['brier']:.4f} | {h['ece_10bin']:.4f} |")
mp = M["majority_prior"]["holdout"]
A("")
A(f"Majority-class holdout accuracy: {mp['accuracy_majority_class']:.4f}. The prior baseline has ROC-AUC 0.5 by construction. "
  f"Age alone reaches holdout ROC-AUC {M['age_only_logistic']['holdout']['roc_auc']:.4f}; PhotoAmt alone reaches "
  f"{M['photoamt_only_logistic']['holdout']['roc_auc']:.4f}, below 0.5, so on unseen rescuers the PhotoAmt-only ranking is slightly reversed.")
A("")
A("## 2. Challenger definition and result")
A("")
A("The deployed champion already uses description length (desc_words, desc_chars), sentiment score, magnitude and sentence count "
  "from train_sentiment, and image-metadata summaries averaged over all of a pet's photos (meta_top_label_score, meta_second_label_score, "
  "meta_label_count, meta_crop_conf, meta_brightness). The challenger therefore adds what the champion does not have:")
A("")
A(f"- **First-photo metadata** (train_metadata PetID-1.json, present for {100*r['first_photo_meta_coverage']:.1f}% of profiles): label count, top / second / mean label score, "
  "top-label group (labels with >= 50 pets, else 'other'), flags for kitten/puppy, human and cage labels, crop confidence, number of dominant colours, "
  "brightness and saturation of the dominant colour, dominant-colour pixel fraction and score, top-3 colour pixel fraction.")
A("- **Rescuer listing count** computed only from the training part of each fold (plus log1p and a seen-in-train flag).")
A("")
A("Both challenger learners (logistic regression and the exportable numpy GBDT) are cheap and use only the bundle format the browser engine already runs.")
A("")
A("| Comparison vs champion | CV AUC diff | Champion CV sd | Beats champion by > CV sd | Folds won (of 5) | Holdout AUC diff | Holdout rescuer-bootstrap 95% CI of diff |")
A("|---|---|---|---|---|---|---|")
for k, c in C.items():
    b = c["holdout_grouped_bootstrap_auc_diff"]
    A(f"| {labels[k][0]} | {c['cv_auc_diff_vs_champion']:+.4f} | {c['champion_cv_sd']:.4f} | {c['beats_champion_by_more_than_cv_sd']} | "
      f"{c['folds_won']} | {c['holdout_auc_diff_vs_champion']:+.4f} | [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] |")
A("")
seen = M["challenger_numpy_gbdt"]["cv"]["validation_rows_with_rescuer_seen_in_train_share"]
A(f"**Rescuer listing count is unusable under rescuer-grouped validation.** Because no rescuer is shared between training and validation, "
  f"the share of validation rows whose rescuer was seen in training is 0.0 in every CV fold ({seen}), and "
  f"{M['challenger_numpy_gbdt']['holdout_rows_with_rescuer_seen_in_dev_share']} on the holdout. The feature is constant (0) for every evaluated row, "
  "and its permutation importance is 0. It only adds noise through the training rows.")
A("")
cg = C["challenger_numpy_gbdt"]; fp = C["ablation_champion_plus_first_photo_gbdt"]
A(f"**Decision: keep the champion.** The GBDT challenger changes CV ROC-AUC by {cg['cv_auc_diff_vs_champion']:+.4f} "
  f"(champion CV sd {cg['champion_cv_sd']:.4f}) and wins {cg['folds_won']} of 5 folds; the logistic challenger is also below the champion in CV. "
  f"The best variant, champion + first-photo metadata without the rescuer count, gains only {fp['cv_auc_diff_vs_champion']:+.4f} in CV "
  f"(holdout {fp['holdout_auc_diff_vs_champion']:+.4f}, bootstrap CI [{fp['holdout_grouped_bootstrap_auc_diff']['ci95'][0]:+.4f}, "
  f"{fp['holdout_grouped_bootstrap_auc_diff']['ci95'][1]:+.4f}]), far short of the 'more than one CV sd' adoption bar. "
  "The challenger is recorded here as an ablation; the notebook, bundle and demo keep the champion.")
A("")
A("Browser export: the challenger features are plain numeric/one-hot columns, so a logistic or numpy-GBDT challenger could be exported in the existing bundle format. "
  "It was not exported because it was not adopted. First-photo metadata would also require the Google Vision metadata to be available client-side, which the demo does not compute.")
A("")
A("Challenger (GBDT) holdout permutation importance, added features only (ROC-AUC drop):")
A("")
for row in r["challenger_permutation_importance_extra_features"][:8]:
    A(f"- {row['feature']}: {row['mean_auc_drop']:+.4f} ± {row['std']:.4f}")
A("")
A("## 3. Error analysis of the deployed champion (rescuer-grouped holdout, n = %d)" % EA["n_holdout"])
A("")
A(f"### Calibration by decile (holdout ECE {EA['ece_10bin']:.4f})")
A("")
A("| Decile | n | predicted range | mean predicted | observed rate | observed − predicted |")
A("|---|---|---|---|---|---|")
for d in EA["calibration_by_decile"]:
    A(f"| {d['decile']} | {d['n']} | {d['pred_min']:.3f}–{d['pred_max']:.3f} | {d['mean_pred']:.3f} | {d['observed_rate']:.3f} | {d['gap_obs_minus_pred']:+.3f} |")
A("")
A("### Slices")
A("")
A("| Slice | n | base rate | mean predicted | ROC-AUC | Brier | ECE |")
A("|---|---|---|---|---|---|---|")
for s in EA["slices"]:
    A(f"| {s['slice']} | {s['n']} | {s['base_rate']:.3f} | {s['mean_pred']:.3f} | {s['roc_auc']:.3f} | {s['brier']:.3f} | {s['ece_10bin']:.3f} |")
A("")
E = EA["errors"]
A(f"### Errors at threshold 0.5 (accuracy {E['accuracy_at_0.5']:.4f})")
A("")
A("Counts: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in E["counts"].items()) + ".")
A("")
A("| Group | median Age (months) | share dog | share Sterilized = No | share Breed1 = Mixed Breed (307) | share Quantity > 1 | median desc words | mean predicted |")
A("|---|---|---|---|---|---|---|---|")
for k, p in E["profiles"].items():
    A(f"| {k.replace('_', ' ')} | {p['Age']:.0f} | {p['share_dog']:.3f} | {p['share_sterilized_no']:.3f} | {p['share_breed1_307']:.3f} | "
      f"{p['share_mixed_breed_group']:.3f} | {p['desc_words']:.0f} | {p['mean_pred']:.3f} |")
A("")
for key, title in [("top25_confident_false_positives", "25 most confident false positives (predicted slow, adopted within 30 days)"),
                   ("top25_confident_false_negatives", "25 most confident false negatives (predicted fast, slow or not adopted)")]:
    s = E[key]
    A(f"**{title}.** Predicted range {s['pred_range'][0]:.3f}–{s['pred_range'][1]:.3f}; share dog {s['share_dog']:.2f}; "
      f"median age {s['median_age_months']:.0f} months; share not sterilized {s['share_sterilized_no']:.2f}; "
      f"share Quantity > 1: {s['share_quantity_gt1']:.2f}; median PhotoAmt {s['median_photoamt']:.0f}; share free {s['share_fee_0']:.2f}; "
      "top breeds: " + ", ".join(f"{k} {v}" for k, v in s["top_breeds"].items()) + "; AdoptionSpeed counts: "
      + ", ".join(f"{k}: {v}" for k, v in s["adoption_speed_counts"].items()) + ".")
    A("")
ec = EA["error_concentration"]
A(f"Errors are not driven by a few rescuers: the 10 holdout rescuers with the most errors account for "
  f"{100*ec['share_of_errors_from_top10_rescuers_by_error_count']:.1f}% of errors and "
  f"{100*ec['share_of_holdout_rows_from_those_top10_rescuers']:.1f}% of holdout rows ({ec['holdout_rescuers']} holdout rescuers, {ec['total_errors']} errors). "
  "No rescuer IDs, pet names or descriptions are included in these outputs.")
A("")
A("### Key findings")
A("")
d = EA["calibration_by_decile"]
sl = {s["slice"]: s for s in EA["slices"]}
A(f"1. Ranking is sound but probabilities are compressed: observed slow-adoption rises from {d[0]['observed_rate']:.3f} (decile 1) to {d[-1]['observed_rate']:.3f} (decile 10), "
  f"while the model over-predicts in the lower deciles (decile 5 gap {d[4]['gap_obs_minus_pred']:+.3f}) and under-predicts at the top (decile 10 gap {d[-1]['gap_obs_minus_pred']:+.3f}).")
A(f"2. Species: dogs have a higher slow-adoption rate ({sl['species = Dog']['base_rate']:.3f} vs {sl['species = Cat']['base_rate']:.3f}) and are ranked better "
  f"(ROC-AUC {sl['species = Dog']['roc_auc']:.3f} vs {sl['species = Cat']['roc_auc']:.3f}).")
A(f"3. Listings with no photo are rare (n = {sl['PhotoAmt = 0']['n']}) but high risk (base rate {sl['PhotoAmt = 0']['base_rate']:.3f}); the model under-predicts them "
  f"(mean {sl['PhotoAmt = 0']['mean_pred']:.3f}, ECE {sl['PhotoAmt = 0']['ece_10bin']:.3f}).")
A(f"4. Paid listings (Fee > 0, n = {sl['Fee > 0']['n']}) are ranked slightly worse (ROC-AUC {sl['Fee > 0']['roc_auc']:.3f} vs {sl['Fee = 0']['roc_auc']:.3f}) "
  f"and are less calibrated (ECE {sl['Fee > 0']['ece_10bin']:.3f} vs {sl['Fee = 0']['ece_10bin']:.3f}).")
tfp, tfn = E["top25_confident_false_positives"], E["top25_confident_false_negatives"]
A(f"5. Confident false positives are mostly older mixed-breed dogs (share dog {tfp['share_dog']:.2f}, median age {tfp['median_age_months']:.0f} months); "
  f"confident false negatives are mostly young pets (median age {tfn['median_age_months']:.0f} months, share dog {tfn['share_dog']:.2f}) that look like the fast-adopted young profile. "
  "False negatives otherwise resemble true negatives, so the listing fields alone do not separate them.")
A("")
A("Figure: " + ", ".join(r["figures"]))
A("")
(ART / "validation-2026-12-28.md").write_text("\n".join(L))
print("wrote", ART / "validation-2026-12-28.md")
