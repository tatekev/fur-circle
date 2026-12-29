#!/usr/bin/env python3
"""
Train the REAL-DATA PetFinder.my models and merge them into the browser bundle.

Run AFTER ml/train_and_eval.py (which trains the synthetic donor_conversion and
bot_filter models, because the official starter data has no donation, ask or bot logs):

    .venv/bin/python ml/train_and_eval.py
    .venv/bin/python ml/train_official.py

Real official data (Kaggle starter data for petfinder-ai-fur-good):
  adoption_priority  - P(AdoptionSpeed >= 3): pet is adopted only after 31+ days, or not
                       within 100 days. 14,993 real PetFinder.my profiles.
                       Split by RescuerID so no rescuer appears in both train and test.
  photo_appeal       - P(Pawpularity >= 40) from the 12 official photo-composition flags.
                       9,912 real PetFinder.my photos. Pawpularity is derived from profile
                       page views, so it is a real engagement signal, not a donation signal.

Outputs: updates ml/artifacts/{metrics.json, metrics.md, model_bundle.json,
parity_vectors.json, permutation_importance.csv, figures/*.png} and writes
demo/model_bundle.js.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_and_eval as T  # noqa: E402
import official_features as OF  # noqa: E402

ROOT = T.ROOT
ART = T.ART
FIG = T.FIG
SEED = T.SEED

ADOPTION_NUMERIC = ["Age", "log_age", "Quantity", "Fee", "fee_free", "VideoAmt", "PhotoAmt", "desc_words",
                    "desc_chars", "has_name", "has_video", "has_second_breed", "n_colors",
                    "sent_score", "sent_magnitude", "sent_sentences", "has_sentiment",
                    "meta_photos", "meta_top_label_score", "meta_second_label_score", "meta_label_count",
                    "meta_crop_conf", "meta_brightness"]
ADOPTION_CATEGORICAL = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
                        "Health", "State", "Color1", "Breed1"]
PAW_FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human",
             "Occlusion", "Info", "Blur"]
PAW_THRESHOLD = 40  # fixed before looking at the holdout; near the 75th percentile (46) and above the median (33)


def _fit_prep(train_df, numeric, categorical):
    return T.Prep(numeric, categorical).fit(train_df)


def cv_grouped(df, target, numeric, categorical, groups=None, folds=5):
    """Cross-validation with preprocessing refit inside each fold.
    groups: if given, folds are stratified AND grouped (no group in both train and validation)."""
    y = df[target].to_numpy()
    if groups is None:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
        split_iter = splitter.split(df, y)
    else:
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
        split_iter = splitter.split(df, y, groups)
    splits = list(split_iter)
    results, oof = {}, {}
    for name, factory in T.MODELS.items():
        per_fold, preds = [], np.zeros(len(y))
        for tr, te in splits:
            prep = _fit_prep(df.iloc[tr], numeric, categorical)
            Xtr, _ = prep.transform(df.iloc[tr])
            Xte, _ = prep.transform(df.iloc[te])
            mdl = factory().fit(Xtr, y[tr])
            p = mdl.predict_proba(Xte)
            preds[te] = p
            per_fold.append(T.score(y[te], p))
        agg = {}
        for k in per_fold[0]:
            vals = np.array([f[k] for f in per_fold])
            agg[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}
        agg["top_decile_lift_oof"] = T.top_decile_lift(y, preds)
        results[name] = agg
        oof[name] = preds
    return results


def train_real_task(name, df, target, numeric, categorical, groups, slice_defs, trained_on, figures,
                    target_definition):
    y_all = df[target].to_numpy()
    if groups is not None:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        dev_idx, test_idx = next(iter(sgkf.split(df, y_all, groups)))
    else:
        dev_idx, test_idx = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=y_all)
    dev = df.iloc[dev_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    dev_groups = None if groups is None else groups[dev_idx]
    overlap = None
    if groups is not None:
        overlap = int(len(set(groups[dev_idx]) & set(groups[test_idx])))
        assert overlap == 0, "group leakage between development and holdout"

    print(f"\n=== {name} (REAL official PetFinder.my data, n={len(df)}, dev={len(dev)}, holdout={len(test)}, "
          f"positive rate={y_all.mean():.3f}) ===")
    cv = cv_grouped(dev, target, numeric, categorical, dev_groups)
    for m, r in cv.items():
        print(f"  CV {m:28s} ROC-AUC {r['roc_auc']['mean']:.4f}±{r['roc_auc']['std']:.4f}  "
              f"PR-AUC {r['pr_auc']['mean']:.4f}  Brier {r['brier']['mean']:.4f}  ECE {r['ece_10bin']['mean']:.4f}")

    deployable = ["logistic_regression", "numpy_gbdt_exportable"]
    chosen = min(deployable, key=lambda m: cv[m]["log_loss"]["mean"])
    prep = _fit_prep(dev, numeric, categorical)
    Xdev, feat_names = prep.transform(dev)
    Xte, _ = prep.transform(test)
    ydev, yte = dev[target].to_numpy(), test[target].to_numpy()
    final = T.MODELS[chosen]().fit(Xdev, ydev)
    p_test = final.predict_proba(Xte)
    hold = T.score(yte, p_test)
    hold["top_decile_lift"] = T.top_decile_lift(yte, p_test)
    # holdout scores of every candidate, for transparency
    holdout_by_model = {}
    for m in T.MODELS:
        pm = T.MODELS[m]().fit(Xdev, ydev).predict_proba(Xte)
        holdout_by_model[m] = T.score(yte, pm)
    print(f"  chosen deployable model: {chosen}")
    print(f"  HOLDOUT ROC-AUC {hold['roc_auc']:.4f}  PR-AUC {hold['pr_auc']:.4f}  Brier {hold['brier']:.4f}  "
          f"ECE {hold['ece_10bin']:.4f}  top-decile lift {hold['top_decile_lift']:.2f}")

    imp = T.manual_permutation_importance(final, Xte, yte, feat_names, n_repeats=5)
    print("  top permutation importances (holdout ROC-AUC drop):")
    for f, mu, sd in imp[:8]:
        print(f"    {f:32s} {mu:+.4f} ± {sd:.4f}")

    slice_rows = []
    for col, bins in slice_defs:
        slice_rows += T.slices(test, yte, p_test, col, bins)

    # prioritization table: observed outcome rate by predicted-risk quintile (real outcomes)
    q = pd.qcut(pd.Series(p_test).rank(method="first"), 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
    quint = []
    for lab, idx in pd.Series(np.arange(len(test))).groupby(q.to_numpy(), observed=True):
        ii = idx.to_numpy()
        quint.append({"quintile": str(lab), "n": int(len(ii)), "mean_pred": float(p_test[ii].mean()),
                      "observed_rate": float(yte[ii].mean())})

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.calibration import calibration_curve
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        frac, meanp = calibration_curve(yte, p_test, n_bins=10, strategy="quantile")
        ax[0].plot([0, 1], [0, 1], "--", color="#999")
        ax[0].plot(meanp, frac, "o-", color="#c0562f")
        ax[0].set_title(f"{name}: calibration (real-data holdout)")
        ax[0].set_xlabel("mean predicted")
        ax[0].set_ylabel("observed fraction")
        top = imp[:10][::-1]
        ax[1].barh([t[0] for t in top], [t[1] for t in top], xerr=[t[2] for t in top], color="#3d7a5a")
        ax[1].set_title("permutation importance (top 10)")
        fig.tight_layout()
        fig.savefig(FIG / f"{name}.png", dpi=110)
        plt.close(fig)
        figures.append(str((FIG / f"{name}.png").relative_to(ROOT)))
    except Exception as e:
        print("  (figure skipped:", e, ")")

    bundle = {"task": name, "model_type": chosen, "prep": prep.spec(), "feature_names": feat_names,
              "model": final.export(), "trained_on": trained_on, "derived_features": {},
              "target_definition": target_definition, "holdout": hold}
    sample = test.sample(n=min(300, len(test)), random_state=SEED)
    Xs, _ = prep.transform(sample)
    ps = final.predict_proba(Xs)
    raw_cols = [c for c in numeric + categorical if c in df.columns]
    rows = json.loads(sample[raw_cols].to_json(orient="records"))
    for row in rows:  # categorical values as strings, exactly as Prep encodes them
        for c in categorical:
            if row.get(c) is not None:
                row[c] = str(row[c])
    parity = {"task": name, "rows": rows, "python_proba": [float(x) for x in ps]}

    result = {
        "data": trained_on, "target_definition": target_definition,
        "n_rows": int(len(df)), "n_dev": int(len(dev)), "n_holdout": int(len(test)),
        "positive_rate": float(y_all.mean()),
        "split": ("StratifiedGroupKFold(5) by RescuerID; 1 fold held out; groups disjoint (overlap checked = %s)" % overlap)
                 if groups is not None else "StratifiedKFold-style 80/20 holdout, stratified on target",
        "cv_folds": 5, "cv_scheme": "grouped by RescuerID, preprocessing refit per fold" if groups is not None
                    else "stratified, preprocessing refit per fold",
        "cv": cv, "chosen_deployable_model": chosen, "holdout": hold, "holdout_by_model": holdout_by_model,
        "permutation_importance": [{"feature": f, "mean_auc_drop": float(mu), "std": float(sd)} for f, mu, sd in imp],
        "error_slices_holdout": slice_rows,
        "holdout_quintiles": quint,
    }
    return result, bundle, parity, (test, p_test)


def multiclass_reference(df, groups):
    """Reference only (not exported): 5-class AdoptionSpeed with quadratic weighted kappa,
    the metric of the original 2019 competition. sklearn HistGradientBoostingClassifier."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    y = df["AdoptionSpeed"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev_idx, test_idx = next(iter(sgkf.split(df, (y >= 3).astype(int), groups)))
    prep = _fit_prep(df.iloc[dev_idx], ADOPTION_NUMERIC, ADOPTION_CATEGORICAL)
    Xd, _ = prep.transform(df.iloc[dev_idx])
    Xt, _ = prep.transform(df.iloc[test_idx])
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=6, random_state=SEED).fit(Xd, y[dev_idx])
    pred = m.predict(Xt)
    k = float(cohen_kappa_score(y[test_idx], pred, weights="quadratic"))
    majority = float(cohen_kappa_score(y[test_idx], np.full(len(test_idx), pd.Series(y[dev_idx]).mode()[0]), weights="quadratic"))
    return {"model": "sklearn HistGradientBoostingClassifier (5-class)", "holdout_quadratic_weighted_kappa": k,
            "majority_class_kappa": majority, "accuracy": float((pred == y[test_idx]).mean()),
            "note": "Reference metric on the rescuer-grouped holdout; not exported to the browser."}


def main():
    t0 = time.time()
    metrics = json.loads((ART / "metrics.json").read_text())
    bundles = json.loads((ART / "model_bundle.json").read_text())
    parities = json.loads((ART / "parity_vectors.json").read_text())
    figures = list(metrics.get("figures", []))

    # The synthetic campaign_success model is kept only as a clearly labeled placeholder for the
    # campaign-coach tab; the real PetFinder models are adoption_priority and photo_appeal.
    for k in ("campaign_success", "donor_conversion", "bot_filter"):
        if k in bundles:
            bundles[k]["trained_on"] = "SYNTHETIC benchmark v1 (ml/synth.py) - not real PetFinder.my data"
            bundles[k]["data_status"] = "synthetic"
    for k in ("campaign_success", "donor_conversion", "bot_filter"):
        if k in metrics["tasks"]:
            metrics["tasks"][k]["data_status"] = "SYNTHETIC (ml/synth.py)"

    ad = OF.build_adoption()
    groups = ad["RescuerID"].to_numpy()
    r, b, par, (test, p_test) = train_real_task(
        "adoption_priority", ad, "slow_adoption", ADOPTION_NUMERIC, ADOPTION_CATEGORICAL, groups,
        slice_defs=[("species", None), ("Health", None), ("fee_free", None), ("PhotoAmt", [-0.1, 0.5, 2.5, 5.5, 31])],
        trained_on="REAL official PetFinder.my Adoption Prediction starter data (14,993 profiles)",
        figures=figures,
        target_definition="slow_adoption = 1 if AdoptionSpeed >= 3 (adopted after 31-90 days, or not adopted after 100 days)")
    r["multiclass_reference"] = multiclass_reference(ad, groups)
    print("  5-class reference QWK:", round(r["multiclass_reference"]["holdout_quadratic_weighted_kappa"], 4))
    # share of holdout pets that were NOT adopted within 100 days, by predicted quintile
    na = test["not_adopted_100d"].to_numpy()
    q = pd.qcut(pd.Series(p_test).rank(method="first"), 5, labels=False).to_numpy()
    r["holdout_not_adopted_100d_by_predicted_quintile"] = [
        {"quintile": int(k) + 1, "n": int((q == k).sum()), "not_adopted_100d_rate": float(na[q == k].mean())}
        for k in range(5)]
    metrics.setdefault("real_data_tasks", {})["adoption_priority"] = r
    bundles["adoption_priority"], parities["adoption_priority"] = b, par
    bundles["adoption_priority"]["data_status"] = "real"

    pw = OF.build_pawpularity()
    pw = pw.copy()
    pw["high_pawpularity"] = (pw["Pawpularity"] >= PAW_THRESHOLD).astype(int)
    r2, b2, par2, _ = train_real_task(
        "photo_appeal", pw, "high_pawpularity", PAW_FLAGS, [], None,
        slice_defs=[("Face", None), ("Blur", None), ("Group", None)],
        trained_on="REAL official PetFinder.my Pawpularity starter data (9,912 photos)",
        figures=figures,
        target_definition=f"high_pawpularity = 1 if Pawpularity >= {PAW_THRESHOLD} (score derived from profile page views)")
    metrics["real_data_tasks"]["photo_appeal"] = r2
    bundles["photo_appeal"], parities["photo_appeal"] = b2, par2
    bundles["photo_appeal"]["data_status"] = "real"

    metrics["data_status"] = ("MIXED: adoption_priority and photo_appeal are trained on REAL official PetFinder.my starter "
                              "data. campaign_success, donor_conversion and bot_filter are SYNTHETIC (ml/synth.py) because "
                              "the official data has no fundraising campaign, donation, ask or bot logs.")
    metrics["official_training_seconds"] = round(time.time() - t0, 1)
    metrics["figures"] = list(dict.fromkeys(figures))

    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ART / "model_bundle.json").write_text(json.dumps(bundles, separators=(",", ":")))
    (ART / "parity_vectors.json").write_text(json.dumps(parities, separators=(",", ":")))
    imp_rows = []
    for task, rr in list(metrics["tasks"].items()) + list(metrics["real_data_tasks"].items()):
        for row in rr["permutation_importance"]:
            imp_rows.append({"task": task, **row})
    pd.DataFrame(imp_rows).to_csv(ART / "permutation_importance.csv", index=False)
    write_bundle_js(bundles)
    append_metrics_md(metrics)
    print(f"\nmodel_bundle.json size: {(ART / 'model_bundle.json').stat().st_size / 1024:.1f} KB")


def write_bundle_js(bundles):
    header = ("/* Generated from ml/artifacts/model_bundle.json. Do not edit by hand.\n"
              " * adoption_priority and photo_appeal: trained on REAL official PetFinder.my starter data.\n"
              " * campaign_success, donor_conversion, bot_filter: SYNTHETIC benchmark (see DATA-CARD.md).\n"
              " * Loaded as a classic script so demo/index.html works over HTTP and from file://. */\n")
    body = json.dumps(bundles, separators=(",", ":"))
    (ROOT / "demo" / "model_bundle.js").write_text(
        header + "(function (root) {\n  \"use strict\";\n  var bundle = " + body +
        ";\n  if (typeof module !== \"undefined\" && module.exports) module.exports = bundle;\n"
        "  root.FUR_CIRCLE_BUNDLE = bundle;\n})(typeof window !== \"undefined\" ? window : globalThis);\n")


def append_metrics_md(metrics):
    lines = ["", "# Real official PetFinder.my data - model metrics", "",
             "**" + metrics["data_status"] + "**", ""]
    for task, r in metrics["real_data_tasks"].items():
        lines += [f"## {task}", "", f"Data: {r['data']}", "", f"Target: {r['target_definition']}", "",
                  f"Rows {r['n_rows']}, development {r['n_dev']}, holdout {r['n_holdout']}, positive rate {r['positive_rate']:.3f}. "
                  f"Split: {r['split']}. CV: {r['cv_scheme']}.", "",
                  "| Model | CV ROC-AUC | CV PR-AUC | CV Brier | CV ECE | Holdout ROC-AUC | Holdout Brier |",
                  "|---|---|---|---|---|---|---|"]
        for m, c in r["cv"].items():
            hb = r["holdout_by_model"][m]
            lines.append(f"| {m} | {c['roc_auc']['mean']:.4f} ± {c['roc_auc']['std']:.4f} | {c['pr_auc']['mean']:.4f} | "
                         f"{c['brier']['mean']:.4f} | {c['ece_10bin']['mean']:.4f} | {hb['roc_auc']:.4f} | {hb['brier']:.4f} |")
        h = r["holdout"]
        lines += ["", f"Chosen deployable model: **{r['chosen_deployable_model']}**. Holdout ROC-AUC {h['roc_auc']:.4f}, "
                  f"PR-AUC {h['pr_auc']:.4f}, Brier {h['brier']:.4f}, ECE {h['ece_10bin']:.4f}, top-decile lift {h['top_decile_lift']:.2f}.", ""]
        if "multiclass_reference" in r:
            mc = r["multiclass_reference"]
            lines += [f"5-class AdoptionSpeed reference (not exported): quadratic weighted kappa {mc['holdout_quadratic_weighted_kappa']:.4f} "
                      f"on the rescuer-grouped holdout.", ""]
        lines += ["Observed outcome rate by predicted quintile (holdout):", "", "| Quintile | n | mean predicted | observed rate |",
                  "|---|---|---|---|"]
        for qq in r["holdout_quintiles"]:
            lines.append(f"| {qq['quintile']} | {qq['n']} | {qq['mean_pred']:.3f} | {qq['observed_rate']:.3f} |")
        lines += ["", "Top permutation importances (holdout ROC-AUC drop):", ""]
        for row in r["permutation_importance"][:8]:
            lines.append(f"- {row['feature']}: {row['mean_auc_drop']:+.4f} ± {row['std']:.4f}")
        lines += ["", "Holdout error slices:", "", "| Slice | n | base rate | mean pred | ROC-AUC | Brier |", "|---|---|---|---|---|---|"]
        for s in r["error_slices_holdout"]:
            lines.append(f"| {s['slice']} | {s['n']} | {s['base_rate']:.3f} | {s['mean_pred']:.3f} | {s['roc_auc']:.3f} | {s['brier']:.3f} |")
        lines.append("")
    md = ART / "metrics.md"
    base = md.read_text().split("\n# Real official PetFinder.my data")[0].rstrip() + "\n"
    md.write_text(base + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
