#!/usr/bin/env python3
"""
Validation strengthening for the REAL-DATA listing-priority model (adoption_priority),
Dec 28, 2026. Local only; does not modify model_bundle.json, demo/ or metrics.*.

Reproduces the champion's exact rescuer-grouped splits from ml/train_official.py
(StratifiedGroupKFold(5, shuffle, seed) -> fold 0 = holdout; the same splitter on the
development rows -> 5 CV folds), then evaluates on those SAME splits:
  * baselines: prior/majority, Age-only, log_age-only, PhotoAmt-only logistic regression
  * champion:  numpy_gbdt_exportable on the deployed feature set
  * challenger: champion features + first-photo metadata summary + rescuer listing count
               (count computed from the training part of each fold only)
  * error analysis of the deployed champion on the holdout.

Outputs: ml/artifacts/validation-2026-12-28.{md,json}, ml/artifacts/figures/validation-2026-12-28-*.png
Run: .venv/bin/python ml/validation_2026_12_28/validate_listing_priority.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
ML = HERE.parent
ROOT = ML.parent
sys.path.insert(0, str(ML))
import train_and_eval as T  # noqa: E402
import train_official as TO  # noqa: E402
import official_features as OF  # noqa: E402

ART = ML / "artifacts"
FIG = ART / "figures"
SEED = T.SEED
TARGET = "slow_adoption"

FP_NUMERIC = ["fp_has_meta", "fp_label_count", "fp_top_label_score", "fp_second_label_score", "fp_mean_label_score",
              "fp_has_kitten_puppy_label", "fp_has_human_label", "fp_has_cage_label", "fp_crop_conf", "fp_n_colors",
              "fp_brightness", "fp_saturation", "fp_dom_color_pixel_fraction", "fp_dom_color_score",
              "fp_top3_color_pixel_fraction"]
FP_CATEGORICAL = ["fp_top_label_grp"]
RESCUER = ["rescuer_train_listings", "log_rescuer_train_listings", "rescuer_seen_in_train"]


def load():
    ad = OF.build_adoption().copy()
    fp = pd.read_csv(HERE / "first_photo_meta.csv")
    ad = ad.merge(fp, on="PetID", how="left")
    ad["fp_has_meta"] = ad["fp_has_meta"].fillna(0).astype(int)
    top = fp["fp_top_label"].value_counts()
    keep = set(top[top >= 50].index)
    ad["fp_top_label_grp"] = ad["fp_top_label"].where(ad["fp_top_label"].isin(keep), "other")
    ad.loc[ad["fp_has_meta"] == 0, "fp_top_label_grp"] = "no_first_photo_meta"
    return ad


def add_rescuer_count(frame, train_rescuers):
    counts = pd.Series(train_rescuers).value_counts()
    c = frame["RescuerID"].map(counts).fillna(0).astype(float)
    frame = frame.copy()
    frame["rescuer_train_listings"] = c
    frame["log_rescuer_train_listings"] = np.log1p(c)
    frame["rescuer_seen_in_train"] = (c > 0).astype(int)
    return frame


def splits_like_champion(ad):
    y = ad[TARGET].to_numpy()
    groups = ad["RescuerID"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev_idx, test_idx = next(iter(sgkf.split(ad, y, groups)))
    dev = ad.iloc[dev_idx].reset_index(drop=True)
    test = ad.iloc[test_idx].reset_index(drop=True)
    assert len(set(groups[dev_idx]) & set(groups[test_idx])) == 0
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = list(inner.split(dev, dev[TARGET].to_numpy(), dev["RescuerID"].to_numpy()))
    return dev_idx, test_idx, dev, test, cv


def agg(per_fold):
    out = {}
    for k in per_fold[0]:
        v = np.array([f[k] for f in per_fold])
        out[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "folds": [float(x) for x in v]}
    return out


def run_cv(dev, cv, numeric, categorical, factory, rescuer_feature=False, single=None):
    y = dev[TARGET].to_numpy()
    per_fold, oof = [], np.zeros(len(dev))
    seen_share = []
    for tr, te in cv:
        d_tr, d_te = dev.iloc[tr], dev.iloc[te]
        if rescuer_feature:
            d_tr = add_rescuer_count(d_tr, d_tr["RescuerID"])
            d_te = add_rescuer_count(d_te, dev.iloc[tr]["RescuerID"])
            seen_share.append(float(d_te["rescuer_seen_in_train"].mean()))
        if single is None:
            prep = T.Prep(numeric, categorical).fit(d_tr)
            Xtr, _ = prep.transform(d_tr)
            Xte, _ = prep.transform(d_te)
        else:
            Xtr = d_tr[[single]].astype(float).fillna(d_tr[single].median()).to_numpy()
            Xte = d_te[[single]].astype(float).fillna(d_tr[single].median()).to_numpy()
        m = factory().fit(Xtr, y[tr])
        p = m.predict_proba(Xte)
        oof[te] = p
        per_fold.append(T.score(y[te], p))
    a = agg(per_fold)
    a["top_decile_lift_oof"] = T.top_decile_lift(y, oof)
    if rescuer_feature:
        a["validation_rows_with_rescuer_seen_in_train_share"] = seen_share
    return a, oof


def fit_holdout(dev, test, numeric, categorical, factory, rescuer_feature=False, single=None):
    ydev, yte = dev[TARGET].to_numpy(), test[TARGET].to_numpy()
    d_tr, d_te = dev, test
    if rescuer_feature:
        d_tr = add_rescuer_count(dev, dev["RescuerID"])
        d_te = add_rescuer_count(test, dev["RescuerID"])
    if single is None:
        prep = T.Prep(numeric, categorical).fit(d_tr)
        Xtr, names = prep.transform(d_tr)
        Xte, _ = prep.transform(d_te)
    else:
        prep, names = None, [single]
        Xtr = d_tr[[single]].astype(float).fillna(d_tr[single].median()).to_numpy()
        Xte = d_te[[single]].astype(float).fillna(d_tr[single].median()).to_numpy()
    m = factory().fit(Xtr, ydev)
    p = m.predict_proba(Xte)
    s = T.score(yte, p)
    s["top_decile_lift"] = T.top_decile_lift(yte, p)
    extra = {}
    if rescuer_feature:
        extra["holdout_rows_with_rescuer_seen_in_dev_share"] = float(d_te["rescuer_seen_in_train"].mean())
    return s, p, m, prep, names, Xte, extra


def grouped_bootstrap_auc_diff(y, p_a, p_b, groups, n=1000, seed=SEED):
    """Paired bootstrap over rescuers: AUC(b) - AUC(a)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    diffs = []
    for _ in range(n):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        ii = np.concatenate([idx_by_g[g] for g in samp])
        if len(np.unique(y[ii])) < 2:
            continue
        diffs.append(roc_auc_score(y[ii], p_b[ii]) - roc_auc_score(y[ii], p_a[ii]))
    d = np.array(diffs)
    return {"mean": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "share_b_better": float((d > 0).mean()), "n_boot": int(len(d))}


def deciles(y, p):
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).to_numpy()
    rows = []
    for k in range(10):
        m = q == k
        rows.append({"decile": k + 1, "n": int(m.sum()), "mean_pred": float(p[m].mean()),
                     "observed_rate": float(y[m].mean()), "gap_obs_minus_pred": float(y[m].mean() - p[m].mean()),
                     "pred_min": float(p[m].min()), "pred_max": float(p[m].max())})
    return rows


def slice_rows(test, y, p, mask, label):
    ii = np.where(mask)[0]
    return {"slice": label, "n": int(len(ii)), "base_rate": float(y[ii].mean()), "mean_pred": float(p[ii].mean()),
            "roc_auc": float(roc_auc_score(y[ii], p[ii])) if len(np.unique(y[ii])) > 1 else None,
            "brier": float(brier_score_loss(y[ii], p[ii])), "ece_10bin": T.ece(y[ii], p[ii])}


def error_patterns(test, y, p):
    pred = (p >= 0.5).astype(int)
    kinds = {"true_positive": (pred == 1) & (y == 1), "false_positive": (pred == 1) & (y == 0),
             "true_negative": (pred == 0) & (y == 0), "false_negative": (pred == 0) & (y == 1)}
    prof_cols = ["Age", "PhotoAmt", "Fee", "Quantity", "desc_words", "sent_score", "sent_magnitude",
                 "meta_top_label_score", "VideoAmt"]
    out = {"threshold": 0.5, "counts": {k: int(v.sum()) for k, v in kinds.items()}, "profiles": {}}
    for k, m in kinds.items():
        sub = test[m]
        prof = {c: float(pd.to_numeric(sub[c], errors="coerce").median()) for c in prof_cols}
        prof["share_dog"] = float((sub["species"] == "Dog").mean())
        prof["share_photoamt_0"] = float((sub["PhotoAmt"] == 0).mean())
        prof["share_fee_0"] = float((sub["Fee"] == 0).mean())
        prof["share_sterilized_yes"] = float((sub["Sterilized"] == 1).mean())
        prof["share_sterilized_no"] = float((sub["Sterilized"] == 2).mean())
        prof["share_breed1_307"] = float((sub["Breed1"] == 307).mean())
        prof["share_mixed_breed_group"] = float((sub["Quantity"] > 1).mean())
        prof["median_maturity_size"] = float(sub["MaturitySize"].median())
        prof["share_gender_male"] = float((sub["Gender"] == 1).mean())
        prof["share_named"] = float(sub["has_name"].mean())
        prof["mean_pred"] = float(p[m].mean())
        out["profiles"][k] = prof
    # most confident errors (no identifiers exported)
    fp_idx = np.where(kinds["false_positive"])[0]
    fn_idx = np.where(kinds["false_negative"])[0]
    cols = ["species", "Age", "Breed1", "breed1_name", "Gender", "Sterilized", "Quantity", "Fee", "PhotoAmt",
            "desc_words", "AdoptionSpeed"]
    top_fp = test.iloc[fp_idx[np.argsort(-p[fp_idx])][:25]][cols].copy()
    top_fp["pred"] = np.sort(p[fp_idx])[::-1][:25]
    top_fn = test.iloc[fn_idx[np.argsort(p[fn_idx])][:25]][cols].copy()
    top_fn["pred"] = np.sort(p[fn_idx])[:25]
    def summarize(df):
        return {"n": int(len(df)), "share_dog": float((df.species == "Dog").mean()),
                "median_age_months": float(df.Age.median()),
                "top_breeds": {str(k): int(v) for k, v in df.breed1_name.value_counts().head(5).items()},
                "share_sterilized_no": float((df.Sterilized == 2).mean()),
                "share_quantity_gt1": float((df.Quantity > 1).mean()),
                "median_photoamt": float(df.PhotoAmt.median()), "share_fee_0": float((df.Fee == 0).mean()),
                "adoption_speed_counts": {str(k): int(v) for k, v in df.AdoptionSpeed.value_counts().sort_index().items()},
                "pred_range": [float(df.pred.min()), float(df.pred.max())]}
    out["top25_confident_false_positives"] = summarize(top_fp)
    out["top25_confident_false_negatives"] = summarize(top_fn)
    out["accuracy_at_0.5"] = float((pred == y).mean())
    return out


def main():
    ad = load()
    dev_idx, test_idx, dev, test, cv = splits_like_champion(ad)
    y_te = test[TARGET].to_numpy()
    res = {"seed": SEED, "n_rows": int(len(ad)), "n_dev": int(len(dev)), "n_holdout": int(len(test)),
           "n_rescuers": int(ad.RescuerID.nunique()),
           "positive_rate": float(ad[TARGET].mean()),
           "split": "StratifiedGroupKFold(5, shuffle, seed) by RescuerID; fold 0 held out (same as train_official.py); "
                    "CV = same splitter on development rows; rescuer overlap dev/holdout = 0",
           "first_photo_meta_coverage": float(ad.fp_has_meta.mean())}

    champ_num, champ_cat = TO.ADOPTION_NUMERIC, TO.ADOPTION_CATEGORICAL
    chal_num = champ_num + FP_NUMERIC + RESCUER
    chal_cat = champ_cat + FP_CATEGORICAL

    table = {}
    # baselines
    table["majority_prior"] = {"cv": None, "holdout": None}
    y_dev = dev[TARGET].to_numpy()
    per = []
    for tr, te in cv:
        per.append(T.score(dev[TARGET].to_numpy()[te], np.full(len(te), y_dev[tr].mean())))
    table["majority_prior"]["cv"] = agg(per)
    p_prior = np.full(len(test), y_dev.mean())
    s = T.score(y_te, p_prior); s["top_decile_lift"] = T.top_decile_lift(y_te, p_prior)
    s["accuracy_majority_class"] = float(((p_prior >= 0.5).astype(int) == y_te).mean())
    table["majority_prior"]["holdout"] = s
    table["majority_prior"]["note"] = "constant prediction = training-fold positive rate; ROC-AUC is 0.5 by construction"

    oofs = {}
    for nm, col in [("age_only_logistic", "Age"), ("log_age_only_logistic", "log_age"), ("photoamt_only_logistic", "PhotoAmt")]:
        a, oof = run_cv(dev, cv, None, None, T.LogReg, single=col)
        s, p, *_ = fit_holdout(dev, test, None, None, T.LogReg, single=col)
        table[nm] = {"cv": a, "holdout": s, "feature": col}
        oofs[nm] = p

    # champion (deployed) and its logistic sibling, all champion candidates
    hold_preds = {}
    for nm, fac in [("champion_numpy_gbdt_exportable", T.NumpyGBDT), ("champion_features_logistic", T.LogReg)]:
        a, oof = run_cv(dev, cv, champ_num, champ_cat, fac)
        s, p, m, prep, names, Xte, _ = fit_holdout(dev, test, champ_num, champ_cat, fac)
        table[nm] = {"cv": a, "holdout": s}
        hold_preds[nm] = p
        if nm == "champion_numpy_gbdt_exportable":
            champ_model, champ_Xte = m, Xte

    # challengers
    for nm, fac in [("challenger_numpy_gbdt", T.NumpyGBDT), ("challenger_logistic", T.LogReg)]:
        a, oof = run_cv(dev, cv, chal_num, chal_cat, fac, rescuer_feature=True)
        s, p, m, prep, names, Xte, extra = fit_holdout(dev, test, chal_num, chal_cat, fac, rescuer_feature=True)
        table[nm] = {"cv": a, "holdout": s, **extra}
        hold_preds[nm] = p

    # ablation: challenger features WITHOUT the rescuer count (isolates first-photo metadata)
    for nm, fac in [("ablation_champion_plus_first_photo_gbdt", T.NumpyGBDT)]:
        a, oof = run_cv(dev, cv, champ_num + FP_NUMERIC, champ_cat + FP_CATEGORICAL, fac)
        s, p, *_ = fit_holdout(dev, test, champ_num + FP_NUMERIC, champ_cat + FP_CATEGORICAL, fac)
        table[nm] = {"cv": a, "holdout": s}
        hold_preds[nm] = p
    # ablation: rescuer count only added
    a, oof = run_cv(dev, cv, champ_num + RESCUER, champ_cat, T.NumpyGBDT, rescuer_feature=True)
    s, p, _, _, _, _, extra = fit_holdout(dev, test, champ_num + RESCUER, champ_cat, T.NumpyGBDT, rescuer_feature=True)
    table["ablation_champion_plus_rescuer_count_gbdt"] = {"cv": a, "holdout": s, **extra}
    hold_preds["ablation_champion_plus_rescuer_count_gbdt"] = p

    # sanity: reproduce deployed bundle predictions on the holdout
    bundle = json.loads((ART / "model_bundle.json").read_text())["adoption_priority"]
    import subprocess
    res["deployed_bundle_model_type"] = bundle["model_type"]
    res["deployed_bundle_holdout_roc_auc"] = bundle["holdout"]["roc_auc"]
    refit_auc = table["champion_numpy_gbdt_exportable"]["holdout"]["roc_auc"]
    res["champion_refit_matches_recorded_holdout"] = bool(abs(refit_auc - bundle["holdout"]["roc_auc"]) < 1e-9)

    # compare
    ch = table["champion_numpy_gbdt_exportable"]["cv"]["roc_auc"]
    comparisons = {}
    for nm in ["challenger_numpy_gbdt", "challenger_logistic", "ablation_champion_plus_first_photo_gbdt",
               "ablation_champion_plus_rescuer_count_gbdt"]:
        c = table[nm]["cv"]["roc_auc"]
        fold_d = [b - a for a, b in zip(ch["folds"], c["folds"])]
        comparisons[nm] = {
            "cv_auc_diff_vs_champion": c["mean"] - ch["mean"],
            "champion_cv_sd": ch["std"],
            "beats_champion_by_more_than_cv_sd": bool(c["mean"] - ch["mean"] > ch["std"]),
            "paired_fold_diffs": fold_d,
            "folds_won": int(sum(d > 0 for d in fold_d)),
            "holdout_auc_diff_vs_champion": table[nm]["holdout"]["roc_auc"] - refit_auc,
            "holdout_grouped_bootstrap_auc_diff": grouped_bootstrap_auc_diff(
                y_te, hold_preds["champion_numpy_gbdt_exportable"], hold_preds[nm], test["RescuerID"].to_numpy()),
        }
    res["models"] = table
    res["comparisons"] = comparisons

    # ---------------- error analysis on the deployed champion (holdout)
    p = hold_preds["champion_numpy_gbdt_exportable"]
    ea = {"model": "deployed champion adoption_priority (numpy_gbdt_exportable)", "n_holdout": int(len(test))}
    ea["calibration_by_decile"] = deciles(y_te, p)
    ea["ece_10bin"] = T.ece(y_te, p)
    ea["slices"] = [
        slice_rows(test, y_te, p, (test.species == "Dog").to_numpy(), "species = Dog"),
        slice_rows(test, y_te, p, (test.species == "Cat").to_numpy(), "species = Cat"),
        slice_rows(test, y_te, p, (test.PhotoAmt == 0).to_numpy(), "PhotoAmt = 0"),
        slice_rows(test, y_te, p, (test.PhotoAmt > 0).to_numpy(), "PhotoAmt > 0"),
        slice_rows(test, y_te, p, (test.Fee == 0).to_numpy(), "Fee = 0"),
        slice_rows(test, y_te, p, (test.Fee > 0).to_numpy(), "Fee > 0"),
    ]
    ea["errors"] = error_patterns(test, y_te, p)
    # rescuer concentration of errors (counts only, no IDs)
    pred = (p >= 0.5).astype(int)
    err = pred != y_te
    g = pd.DataFrame({"r": test.RescuerID.to_numpy(), "e": err}).groupby("r")["e"].agg(["sum", "count"])
    top = g.sort_values("sum", ascending=False)
    ea["error_concentration"] = {"holdout_rescuers": int(len(g)), "total_errors": int(err.sum()),
                                 "share_of_errors_from_top10_rescuers_by_error_count": float(top["sum"].head(10).sum() / err.sum()),
                                 "share_of_holdout_rows_from_those_top10_rescuers": float(top["count"].head(10).sum() / len(test))}
    # within-species calibration
    ea["calibration_by_species"] = {sp: deciles(y_te[(test.species == sp).to_numpy()], p[(test.species == sp).to_numpy()])
                                    for sp in ["Dog", "Cat"]}
    res["error_analysis"] = ea

    # permutation importance of challenger extra features (challenger gbdt, holdout)
    s, pc, m, prep, names, Xte, _ = fit_holdout(dev, test, chal_num, chal_cat, T.NumpyGBDT, rescuer_feature=True)
    imp = T.manual_permutation_importance(m, Xte, y_te, names, n_repeats=5)
    res["challenger_permutation_importance_top15"] = [{"feature": f, "mean_auc_drop": mu, "std": sd} for f, mu, sd in imp[:15]]
    extra_names = set(FP_NUMERIC + FP_CATEGORICAL + RESCUER)
    res["challenger_permutation_importance_extra_features"] = [
        {"feature": f, "mean_auc_drop": mu, "std": sd} for f, mu, sd in imp
        if f in extra_names or f.split("=")[0] in extra_names]

    # figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
        d = ea["calibration_by_decile"]
        ax[0].plot([0, 1], [0, 1], "--", color="#999")
        ax[0].plot([r["mean_pred"] for r in d], [r["observed_rate"] for r in d], "o-", color="#c0562f")
        ax[0].set_xlabel("mean predicted P(slow adoption)")
        ax[0].set_ylabel("observed slow-adoption rate")
        ax[0].set_title("Champion calibration by decile (real holdout)")
        names_ = ["majority_prior", "age_only_logistic", "photoamt_only_logistic", "champion_features_logistic",
                  "champion_numpy_gbdt_exportable", "challenger_numpy_gbdt", "challenger_logistic"]
        means = [table[n]["cv"]["roc_auc"]["mean"] for n in names_]
        sds = [table[n]["cv"]["roc_auc"]["std"] for n in names_]
        ax[1].barh(names_[::-1], means[::-1], xerr=sds[::-1], color="#3d7a5a")
        ax[1].set_xlim(0.45, 0.75)
        ax[1].set_xlabel("rescuer-grouped CV ROC-AUC (mean ± sd)")
        ax[1].set_title("Baselines vs champion vs challenger")
        fig.tight_layout()
        f1 = FIG / "validation-2026-12-28-calibration-and-comparison.png"
        fig.savefig(f1, dpi=110)
        plt.close(fig)
        res["figures"] = [str(f1.relative_to(ROOT))]
    except Exception as e:  # pragma: no cover
        res["figures"] = [f"figure skipped: {e}"]

    (ART / "validation-2026-12-28.json").write_text(json.dumps(res, indent=2))
    # console summary
    for nm, r in table.items():
        c = r["cv"]["roc_auc"]
        print(f"{nm:45s} CV {c['mean']:.4f} ± {c['std']:.4f}  holdout {r['holdout']['roc_auc']:.4f}  "
              f"brier {r['holdout']['brier']:.4f}")
    print(json.dumps(comparisons, indent=1))
    print("refit matches recorded:", res["champion_refit_matches_recorded_holdout"], bundle["holdout"]["roc_auc"])
    print(json.dumps(ea, indent=1))
    print(json.dumps(res["challenger_permutation_importance_extra_features"], indent=1))
    for k in table:
        for kk in ("validation_rows_with_rescuer_seen_in_train_share", "holdout_rows_with_rescuer_seen_in_dev_share"):
            if kk in table[k] or kk in table[k]["cv"]:
                print(k, kk, table[k].get(kk, table[k]["cv"].get(kk)))


if __name__ == "__main__":
    main()
