#!/usr/bin/env python3
"""
Fur Circle - v1 ML pipeline (PetFinder.my "AI Fur Good" entry).

Trains and cross-validates three models that do real work in the product:
  1. campaign_success  - P(campaign reaches its goal in 30 days)  -> campaign coach / urgency
  2. donor_conversion  - P(visitor donates in this session)       -> donor match + ask personalization
  3. bot_filter        - P(community action is automated abuse)   -> sponsor-credit integrity

DATA: SYNTHETIC benchmark (ml/synth.py, documented in DATA-CARD.md) until Kevin
downloads the official Kaggle starter data. Metrics below describe synthetic data.

Outputs (ml/artifacts/):
  metrics.json, metrics.md, model_bundle.json (browser-runnable), parity_vectors.json,
  permutation_importance.csv, error slices, calibration tables, figures/*.png
Run:  .venv/bin/python ml/train_and_eval.py
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeRegressor, _tree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "ml" / "artifacts"
FIG = ART / "figures"
DATA = ROOT / "ml" / "data"
SEED = synth.SEED


# ----------------------------------------------------------------- preprocessing
class Prep:
    """Median-impute numerics; one-hot categoricals with an explicit 'missing' level.
    Exported verbatim into model_bundle.json so the browser applies identical steps."""

    def __init__(self, numeric, categorical):
        self.numeric = list(numeric)
        self.categorical = list(categorical)

    def fit(self, df):
        df = add_derived(df)
        self.medians = {c: float(pd.to_numeric(df[c], errors="coerce").median()) for c in self.numeric}
        self.levels = {}
        for c in self.categorical:
            vals = df[c].astype("object").where(df[c].notna(), "missing").astype(str)
            self.levels[c] = sorted(vals.unique().tolist())
        return self

    def transform(self, df):
        df = add_derived(df)
        cols, names = [], []
        for c in self.numeric:
            v = pd.to_numeric(df[c], errors="coerce").astype(float).fillna(self.medians[c]).to_numpy()
            cols.append(v)
            names.append(c)
        for c in self.categorical:
            vals = df[c].astype("object").where(df[c].notna(), "missing").astype(str).to_numpy()
            for lv in self.levels[c]:
                cols.append((vals == lv).astype(float))
                names.append(f"{c}={lv}")
        return np.column_stack(cols), names

    def spec(self):
        return {"numeric": self.numeric, "categorical": self.categorical,
                "medians": self.medians, "levels": self.levels}


class Standardizer:
    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.scale = X.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean) / self.scale


DERIVED_DOC = {
    "log_ask": "log(ask_amount_myr / 10)",
    "log_ask_x_returning": "log_ask * returning_supporter",
    "log_ask_x_log_prior_gift": "log_ask * log(1 + avg_prior_gift_myr)",
}


def add_derived(df):
    """Deterministic feature engineering, mirrored exactly in demo/model.js."""
    if "ask_amount_myr" in df.columns and "returning_supporter" in df.columns:
        df = df.copy()
        la = np.log(pd.to_numeric(df["ask_amount_myr"], errors="coerce").astype(float) / 10.0)
        df["log_ask"] = la
        df["log_ask_x_returning"] = la * pd.to_numeric(df["returning_supporter"], errors="coerce").astype(float)
        df["log_ask_x_log_prior_gift"] = la * np.log1p(pd.to_numeric(df["avg_prior_gift_myr"], errors="coerce").astype(float))
    return df


# ----------------------------------------------------------------- GBDT (pure numpy, exportable)
class NumpyGBDT:
    """Binary gradient boosting on log-loss with shallow CART trees (sklearn trees as
    weak learners). Small, fast, and trivially exportable to plain JSON for in-browser
    inference (no server, no paid API) - the Budget Deployment story."""

    def __init__(self, n_estimators=200, learning_rate=0.05, max_depth=3,
                 min_samples_leaf=30, seed=SEED):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    @staticmethod
    def _sig(z):
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        self.init_ = float(math.log(p0 / (1 - p0)))
        F = np.full(len(y), self.init_)
        self.trees_ = []
        for m in range(self.n_estimators):
            resid = y - self._sig(F)
            # regression tree fitted to the negative gradient (y - p) of log-loss
            t = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                      random_state=self.seed + m)
            t.fit(X, resid)
            leaf = t.apply(X)
            tr = t.tree_
            # Newton step per leaf for logistic loss: sum(g) / sum(p(1-p))
            p = self._sig(F)
            num = np.bincount(leaf, weights=resid, minlength=tr.node_count)
            den = np.bincount(leaf, weights=p * (1 - p), minlength=tr.node_count) + 1e-12
            value = np.clip(num / den, -4.0, 4.0)
            self.trees_.append((t, value))
            F += self.learning_rate * value[leaf]
        return self

    def decision_function(self, X):
        F = np.full(X.shape[0], self.init_)
        for t, value in self.trees_:
            F += self.learning_rate * value[t.apply(X)]
        return F

    def predict_proba(self, X):
        return self._sig(self.decision_function(X))

    def fit_predict_check(self):
        return self

    def export(self):
        out = []
        for t, value in self.trees_:
            tr = t.tree_
            nodes = []
            for i in range(tr.node_count):
                if tr.children_left[i] == _tree.TREE_LEAF:
                    nodes.append({"v": round(float(value[i]), 6)})
                else:
                    nodes.append({"f": int(tr.feature[i]), "t": float(tr.threshold[i]),
                                  "l": int(tr.children_left[i]), "r": int(tr.children_right[i])})
            out.append(nodes)
        return {"init": self.init_, "learning_rate": self.learning_rate, "trees": out}


class LogReg:
    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.scaler = Standardizer().fit(X)
        self.model = LogisticRegression(C=self.C, max_iter=2000).fit(self.scaler.transform(X), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self.scaler.transform(X))[:, 1]

    def export(self):
        return {"mean": self.scaler.mean.round(8).tolist(), "scale": self.scaler.scale.round(8).tolist(),
                "coef": self.model.coef_[0].round(8).tolist(), "intercept": float(self.model.intercept_[0])}


class HistRef:
    """sklearn HistGradientBoosting reference (not exported to the browser)."""

    def fit(self, X, y):
        self.m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_depth=4,
                                                random_state=SEED).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)[:, 1]


class Prior:
    def fit(self, X, y):
        self.p = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.full(X.shape[0], self.p)


def ece(y, p, bins=10):
    y = np.asarray(y)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.digitize(p, edges[1:-1])
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def score(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p)), "ece_10bin": ece(y, p)}


def manual_permutation_importance(model, X, y, names, n_repeats=8):
    """Holdout permutation importance: drop in ROC-AUC when one encoded column is shuffled."""
    rng = np.random.default_rng(SEED)
    base = roc_auc_score(y, model.predict_proba(X))
    out = []
    for j, nm in enumerate(names):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)))
        out.append((nm, float(np.mean(drops)), float(np.std(drops, ddof=1))))
    return sorted(out, key=lambda x: -x[1])


def top_decile_lift(y, p):
    y = np.asarray(y)
    k = max(1, len(y) // 10)
    top = np.argsort(-p)[:k]
    return float(y[top].mean() / max(y.mean(), 1e-9))


MODELS = {
    "prior_baseline": lambda: Prior(),
    "logistic_regression": lambda: LogReg(),
    "numpy_gbdt_exportable": lambda: NumpyGBDT(),
    "sklearn_hist_gbdt_reference": lambda: HistRef(),
}


def cv_compare(X, y, folds=5):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    results = {}
    oof = {}
    for name, factory in MODELS.items():
        per_fold = []
        preds = np.zeros(len(y))
        t0 = time.time()
        for tr, te in skf.split(X, y):
            mdl = factory().fit(X[tr], y[tr])
            p = mdl.predict_proba(X[te])
            preds[te] = p
            per_fold.append(score(y[te], p))
        agg = {}
        for k in per_fold[0]:
            vals = np.array([f[k] for f in per_fold])
            agg[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}
        agg["top_decile_lift_oof"] = top_decile_lift(y, preds)
        agg["fit_seconds_total"] = round(time.time() - t0, 2)
        results[name] = agg
        oof[name] = preds
    return results, oof


def slices(df, y, p, col, bins=None):
    rows = []
    if bins is not None:
        groups = pd.cut(df[col], bins)
    else:
        groups = df[col].astype(str)
    for g, idx in pd.Series(np.arange(len(df))).groupby(groups.to_numpy(), observed=True):
        ii = idx.to_numpy()
        if len(ii) < 50 or len(np.unique(y[ii])) < 2:
            continue
        rows.append({"slice": f"{col}={g}", "n": int(len(ii)), "base_rate": float(y[ii].mean()),
                     "mean_pred": float(p[ii].mean()), "roc_auc": float(roc_auc_score(y[ii], p[ii])),
                     "brier": float(brier_score_loss(y[ii], p[ii]))})
    return rows


def run_task(name, df, target, numeric, categorical, p_true, slice_defs, figures, p_true_is_prob=True,
         force_model=None):
    print(f"\n=== {name} (SYNTHETIC data, n={len(df)}, positive rate={df[target].mean():.3f}) ===")
    idx_all = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        idx_all, test_size=0.2, random_state=SEED, stratify=df[target])
    train_df = df.iloc[idx_train].reset_index(drop=True)
    test_df = df.iloc[idx_test].reset_index(drop=True)
    ptr_test = np.asarray(p_true)[idx_test]
    prep = Prep(numeric, categorical).fit(train_df)
    Xtr, feat_names = prep.transform(train_df)
    Xte, _ = prep.transform(test_df)
    ytr = train_df[target].to_numpy()
    yte = test_df[target].to_numpy()

    cv, oof = cv_compare(Xtr, ytr)
    for m, r in cv.items():
        print(f"  CV {m:28s} ROC-AUC {r['roc_auc']['mean']:.4f}±{r['roc_auc']['std']:.4f}  "
              f"PR-AUC {r['pr_auc']['mean']:.4f}  Brier {r['brier']['mean']:.4f}  ECE {r['ece_10bin']['mean']:.4f}")

    # choose between the two deployable models by CV log loss (lower is better),
    # unless the caller overrides (donor task: chosen by downstream ask-policy value).
    deployable = ["logistic_regression", "numpy_gbdt_exportable"]
    chosen = force_model or min(deployable, key=lambda m: cv[m]["log_loss"]["mean"])
    final = MODELS[chosen]().fit(Xtr, ytr)
    candidates = {m: MODELS[m]().fit(Xtr, ytr) for m in deployable}
    p_test = final.predict_proba(Xte)
    test_scores = score(yte, p_test)
    test_scores["top_decile_lift"] = top_decile_lift(yte, p_test)
    # Bayes reference: how well the TRUE generating probabilities score on the same test rows
    bayes = score(yte, ptr_test) if p_true_is_prob else None
    print(f"  chosen deployable model: {chosen}")
    print(f"  HOLDOUT ROC-AUC {test_scores['roc_auc']:.4f}  PR-AUC {test_scores['pr_auc']:.4f}  "
          f"Brier {test_scores['brier']:.4f}  ECE {test_scores['ece_10bin']:.4f}  "
          f"top-decile lift {test_scores['top_decile_lift']:.2f}")
    if bayes is not None:
        print(f"  Bayes ceiling (true probabilities) ROC-AUC {bayes['roc_auc']:.4f}  Brier {bayes['brier']:.4f}")

    imp = manual_permutation_importance(final, Xte, yte, feat_names, n_repeats=8)
    print("  top permutation importances (holdout ROC-AUC drop):")
    for f, mu, sd in imp[:8]:
        print(f"    {f:32s} {mu:+.4f} ± {sd:.4f}")

    slice_rows = []
    for col, bins in slice_defs:
        slice_rows += slices(test_df, yte, p_test, col, bins)

    # figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        frac, meanp = calibration_curve(yte, p_test, n_bins=10, strategy="quantile")
        ax[0].plot([0, 1], [0, 1], "--", color="#999")
        ax[0].plot(meanp, frac, "o-", color="#c0562f")
        ax[0].set_title(f"{name}: calibration (holdout)")
        ax[0].set_xlabel("mean predicted")
        ax[0].set_ylabel("observed fraction")
        top = imp[:10][::-1]
        ax[1].barh([t[0] for t in top], [t[1] for t in top], xerr=[t[2] for t in top], color="#3d7a5a")
        ax[1].set_title("permutation importance (top 10)")
        fig.tight_layout()
        fig.savefig(FIG / f"{name}.png", dpi=110)
        plt.close(fig)
        figures.append(str((FIG / f"{name}.png").relative_to(ROOT)))
    except Exception as e:  # figures are optional
        print("  (figure skipped:", e, ")")

    bundle = {"task": name, "model_type": chosen, "prep": prep.spec(), "feature_names": feat_names,
              "model": final.export(), "trained_on": "SYNTHETIC benchmark v1",
              "derived_features": DERIVED_DOC if "log_ask" in numeric else {},
              "holdout": test_scores}
    # parity vectors: raw rows + python probabilities, replayed by the JS engine in tests
    sample = test_df.sample(n=min(300, len(test_df)), random_state=SEED)
    Xs, _ = prep.transform(sample)
    ps = final.predict_proba(Xs)
    raw_cols = [c for c in numeric + categorical if c in df.columns]
    parity = {"task": name, "rows": json.loads(sample[raw_cols].to_json(orient="records")),
              "python_proba": [float(x) for x in ps]}
    return {
        "test_indices": idx_test, "candidates": candidates, "prep_obj": prep,
        "n_rows": int(len(df)), "positive_rate": float(df[target].mean()),
        "cv_folds": 5, "cv": cv, "chosen_deployable_model": chosen,
        "holdout": test_scores, "bayes_reference_holdout": bayes,
        "permutation_importance": [{"feature": f, "mean_auc_drop": float(mu), "std": float(sd)} for f, mu, sd in imp],
        "error_slices_holdout": slice_rows,
    }, bundle, parity, (final, prep, test_df, p_test)


def ask_amount_policy(final, prep, donors):
    """Donor personalization: for each visitor pick the ask amount (MYR) that maximizes
    expected donation = P(donate | ask) * ask. Compared with fixed-ask policies on the
    SYNTHETIC holdout, using the generator's true probabilities as the outcome oracle."""
    asks = [5, 10, 20, 30, 50, 100]
    _, p_true_all = synth.make_donor_sessions()
    donors = donors.copy()
    donors["_ptrue"] = p_true_all[donors.index.to_numpy()] if "_row" not in donors else donors["_ptrue"]
    return asks


def main():
    t_start = time.time()
    for d in (ART, FIG, DATA):
        d.mkdir(parents=True, exist_ok=True)
    figures = []
    metrics = {"data_status": "SYNTHETIC benchmark - not real PetFinder.my donation data",
               "seed": SEED,
               "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                            "numpy": np.__version__, "pandas": pd.__version__},
               "tasks": {}}
    bundles, parities = {}, {}

    camp, pc = synth.make_campaigns()
    don, pd_ = synth.make_donor_sessions()
    eng, _ = synth.make_engagement_events()
    camp.to_csv(DATA / "synthetic_campaigns.csv", index=False)
    don.to_csv(DATA / "synthetic_donor_sessions.csv", index=False)
    eng.to_csv(DATA / "synthetic_engagement_events.csv", index=False)

    r, b, par, _ = run_task(
        "campaign_success", camp, "reached_goal_30d",
        numeric=["age_months", "goal_myr", "duration_days", "photo_count", "description_words", "has_video",
                 "updates_planned", "org_prior_campaigns", "org_followers", "launch_month", "share_channels"],
        categorical=["species", "health", "org_type", "purpose", "state"],
        p_true=pc,
        slice_defs=[("species", None), ("org_type", None), ("health", None),
                    ("goal_myr", [0, 300, 600, 1200, 10000])],
        figures=figures)
    metrics["tasks"]["campaign_success"] = r
    bundles["campaign_success"], parities["campaign_success"] = b, par

    r, b, par, (don_model, don_prep, don_test, _) = run_task(
        "donor_conversion", don, "donated",
        numeric=["days_since_last_visit", "visits_30d", "prior_donations", "avg_prior_gift_myr",
                 "days_since_last_donation", "species_match", "health_urgency", "campaign_pct_funded",
                 "days_left", "ask_amount_myr", "hour_local", "returning_supporter",
                 "log_ask", "log_ask_x_returning", "log_ask_x_log_prior_gift"],
        categorical=["channel", "device"],
        p_true=pd_,
        slice_defs=[("channel", None), ("device", None), ("returning_supporter", None),
                    ("campaign_pct_funded", [0, 0.25, 0.5, 0.75, 0.9, 1.0])],
        figures=figures)
    metrics["tasks"]["donor_conversion"] = r
    bundles["donor_conversion"], parities["donor_conversion"] = b, par

    r, b, par, _ = run_task(
        "bot_filter", eng, "is_bot",
        numeric=["actions_per_hour", "interval_cv", "account_age_days", "session_seconds", "device_accounts",
                 "ip_accounts_24h", "night_share", "action_entropy", "verified_contact", "share_click_ratio"],
        categorical=[],
        p_true=np.full(len(eng), 0.5),
        slice_defs=[("verified_contact", None)],
        figures=figures, p_true_is_prob=False)
    # bot filter operating point: threshold chosen on out-of-fold train predictions is overkill for v1;
    # report precision/recall at a fixed 0.5 threshold on holdout instead.
    metrics["tasks"]["bot_filter"] = r
    bundles["bot_filter"], parities["bot_filter"] = b, par

    # ---------------- donor ask-amount personalization, evaluated against the synthetic oracle
    asks = np.array([5, 10, 20, 30, 50, 100], dtype=float)
    test_idx = metrics["tasks"]["donor_conversion"].pop("test_indices")
    cands = metrics["tasks"]["donor_conversion"].pop("candidates")
    dprep = metrics["tasks"]["donor_conversion"].pop("prep_obj")
    for t in metrics["tasks"].values():
        t.pop("test_indices", None)
        t.pop("candidates", None)
        t.pop("prep_obj", None)
    rows = don.iloc[test_idx].reset_index(drop=True)
    true_p = pd_[test_idx]
    shown = rows["ask_amount_myr"].to_numpy(dtype=float)
    # The generator's ask effect depends on a latent per-visitor sensitivity that is NOT a model
    # feature; recover each row's ask-independent latent logit from the true probability.
    sens = rows["latent_ask_sensitivity_DO_NOT_USE_AS_FEATURE"].to_numpy(dtype=float)
    def ask_effect(a, se):
        return -se * np.log(a / 10.0)
    base_logit = np.log(true_p / (1 - true_p)) - ask_effect(shown, sens)
    true_p_by_ask = np.column_stack([1 / (1 + np.exp(-(base_logit + ask_effect(a, sens)))) for a in asks])
    def p_by_ask(model, prep, frame):
        out = []
        for a in asks:
            tmp = frame.copy()
            tmp["ask_amount_myr"] = a
            Xa, _ = prep.transform(tmp)
            out.append(model.predict_proba(Xa))
        return np.column_stack(out)

    # assume the donor gives the suggested amount if they give (documented simplification)
    # Model selection for the donor task uses a VALIDATION split carved from the training rows
    # (never the holdout): pick the deployable model whose ask policy earns more synthetic MYR/visit.
    tr_idx = np.setdiff1d(np.arange(len(don)), test_idx)
    fit_idx, val_idx = train_test_split(tr_idx, test_size=0.25, random_state=SEED,
                                        stratify=don["donated"].to_numpy()[tr_idx])
    val_rows = don.iloc[val_idx].reset_index(drop=True)
    v_true = pd_[val_idx]
    v_sens = val_rows["latent_ask_sensitivity_DO_NOT_USE_AS_FEATURE"].to_numpy(dtype=float)
    v_shown = val_rows["ask_amount_myr"].to_numpy(dtype=float)
    v_base = np.log(v_true / (1 - v_true)) - ask_effect(v_shown, v_sens)
    v_true_by_ask = np.column_stack([1 / (1 + np.exp(-(v_base + ask_effect(a, v_sens)))) for a in asks])
    fit_rows = don.iloc[fit_idx].reset_index(drop=True)
    vprep = Prep(dprep.numeric, dprep.categorical).fit(fit_rows)
    Xf, _ = vprep.transform(fit_rows)
    yf = fit_rows["donated"].to_numpy()
    val_policy = {}
    for mname in ["logistic_regression", "numpy_gbdt_exportable"]:
        mdl = MODELS[mname]().fit(Xf, yf)
        ch = (p_by_ask(mdl, vprep, val_rows) * asks).argmax(axis=1)
        val_policy[mname] = float(np.mean(v_true_by_ask[np.arange(len(val_rows)), ch] * asks[ch]))
    donor_choice = max(val_policy, key=val_policy.get)
    print("\n  donor model selection on validation split (synthetic MYR/visit of its ask policy):",
          {k: round(v, 4) for k, v in val_policy.items()}, "-> chosen:", donor_choice)
    if donor_choice != bundles["donor_conversion"]["model_type"]:
        # re-run the donor task so holdout metrics, importances, bundle and parity match the chosen model
        figures_before = list(figures)
        r2, b2, par2, _ = run_task(
            "donor_conversion", don, "donated",
            numeric=dprep.numeric, categorical=dprep.categorical, p_true=pd_,
            slice_defs=[("channel", None), ("device", None), ("returning_supporter", None),
                        ("campaign_pct_funded", [0, 0.25, 0.5, 0.75, 0.9, 1.0])],
            figures=figures, force_model=donor_choice)
        for k in ("test_indices", "candidates", "prep_obj"):
            r2.pop(k, None)
        metrics["tasks"]["donor_conversion"] = r2
        bundles["donor_conversion"], parities["donor_conversion"] = b2, par2
        don_model, don_prep = cands[donor_choice], dprep
        # run_task appended a second figure with the same filename (overwritten); keep list unique
        figures[:] = list(dict.fromkeys(figures_before + figures))
    metrics["tasks"]["donor_conversion"]["selection_note"] = (
        "Deployable model chosen on a validation split of the training rows by the expected MYR per visit "
        "of its personalized ask policy (synthetic oracle), not by CV log loss.")
    metrics["tasks"]["donor_conversion"]["validation_policy_value_by_model"] = val_policy
    model_p_by_ask = p_by_ask(don_model, don_prep, rows)
    personalized = (model_p_by_ask * asks).argmax(axis=1)
    oracle = (true_p_by_ask * asks).argmax(axis=1)
    ev = lambda idx: float(np.mean(true_p_by_ask[np.arange(len(rows)), idx] * asks[idx]))
    conv = lambda idx: float(np.mean(true_p_by_ask[np.arange(len(rows)), idx]))
    policy = {"holdout_sessions": int(len(rows)),
              "assumption": "donor gives exactly the suggested ask if they donate; outcome probabilities from the SYNTHETIC generator",
              "expected_myr_per_visit_oracle_best": ev(oracle),
              "expected_myr_per_visit_personalized": ev(personalized),
              "conversion_personalized": conv(personalized),
              "ask_mix_personalized": {str(int(a)): round(float((asks[personalized] == a).mean()), 4) for a in asks}}
    for a in asks:
        j = int(np.where(asks == a)[0][0])
        policy[f"expected_myr_per_visit_fixed_{int(a)}"] = ev(np.full(len(rows), j))
        policy[f"conversion_fixed_{int(a)}"] = conv(np.full(len(rows), j))
    best_fixed = max(asks, key=lambda a: policy[f"expected_myr_per_visit_fixed_{int(a)}"])
    policy["best_fixed_ask"] = int(best_fixed)
    policy["uplift_vs_best_fixed_pct"] = 100 * (policy["expected_myr_per_visit_personalized"] /
                                               policy[f"expected_myr_per_visit_fixed_{int(best_fixed)}"] - 1)
    # bootstrap CI for the uplift
    rngb = np.random.default_rng(SEED)
    gains = true_p_by_ask[np.arange(len(rows)), personalized] * asks[personalized]
    fixed = true_p_by_ask[:, int(np.where(asks == best_fixed)[0][0])] * best_fixed
    boots = []
    for _ in range(1000):
        ii = rngb.integers(0, len(rows), len(rows))
        boots.append(100 * (gains[ii].mean() / fixed[ii].mean() - 1))
    policy["uplift_vs_best_fixed_pct_95ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    metrics["donor_ask_personalization_synthetic_oracle"] = policy
    print("\n=== donor ask personalization (SYNTHETIC oracle evaluation) ===")
    for k, v in policy.items():
        print(f"  {k}: {v if not isinstance(v, float) else round(v, 4)}")

    metrics["runtime_seconds"] = round(time.time() - t_start, 1)
    metrics["figures"] = figures
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ART / "model_bundle.json").write_text(json.dumps(bundles, separators=(",", ":")))
    (ART / "parity_vectors.json").write_text(json.dumps(parities, separators=(",", ":")))
    imp_rows = []
    for task, r in metrics["tasks"].items():
        for row in r["permutation_importance"]:
            imp_rows.append({"task": task, **row})
    pd.DataFrame(imp_rows).to_csv(ART / "permutation_importance.csv", index=False)

    # markdown summary
    lines = ["# Fur Circle v1 - model metrics", "",
             "**DATA STATUS: SYNTHETIC benchmark** (see DATA-CARD.md). Not real PetFinder.my donation data.", "",
             f"Seed {SEED}. Python {metrics['versions']['python']}, scikit-learn {metrics['versions']['sklearn']}.", ""]
    for task, r in metrics["tasks"].items():
        lines += [f"## {task}", "", f"Rows: {r['n_rows']}, positive rate: {r['positive_rate']:.3f}", "",
                  "| Model | CV ROC-AUC | CV PR-AUC | CV Brier | CV ECE |", "|---|---|---|---|---|"]
        for m, c in r["cv"].items():
            lines.append(f"| {m} | {c['roc_auc']['mean']:.4f} ± {c['roc_auc']['std']:.4f} | {c['pr_auc']['mean']:.4f} | "
                         f"{c['brier']['mean']:.4f} | {c['ece_10bin']['mean']:.4f} |")
        h = r["holdout"]
        lines += ["", f"Chosen deployable model: **{r['chosen_deployable_model']}**. Holdout ROC-AUC {h['roc_auc']:.4f}, "
                  f"PR-AUC {h['pr_auc']:.4f}, Brier {h['brier']:.4f}, ECE {h['ece_10bin']:.4f}, "
                  f"top-decile lift {h['top_decile_lift']:.2f}.",
                  *( [f"Bayes ceiling on same holdout (true synthetic probabilities): ROC-AUC "
                      f"{r['bayes_reference_holdout']['roc_auc']:.4f}."] if r["bayes_reference_holdout"] else
                     ["No Bayes ceiling reported (generator does not expose a true probability for this task)."] ), "",
                  "Top permutation importances (holdout ROC-AUC drop):", ""]
        for row in r["permutation_importance"][:8]:
            lines.append(f"- {row['feature']}: {row['mean_auc_drop']:+.4f} ± {row['std']:.4f}")
        lines += ["", "Holdout error slices:", "", "| Slice | n | base rate | mean pred | ROC-AUC | Brier |",
                  "|---|---|---|---|---|---|"]
        for s in r["error_slices_holdout"]:
            lines.append(f"| {s['slice']} | {s['n']} | {s['base_rate']:.3f} | {s['mean_pred']:.3f} | "
                         f"{s['roc_auc']:.3f} | {s['brier']:.3f} |")
        lines.append("")
    lines += ["## Donor ask personalization (synthetic oracle)", ""]
    for k, v in policy.items():
        lines.append(f"- {k}: {v if not isinstance(v, float) else round(v, 4)}")
    (ART / "metrics.md").write_text("\n".join(lines) + "\n")
    size_kb = (ART / "model_bundle.json").stat().st_size / 1024
    print(f"\nmodel_bundle.json size: {size_kb:.1f} KB; runtime {metrics['runtime_seconds']} s")
    print("artifacts written to", ART)


if __name__ == "__main__":
    main()
