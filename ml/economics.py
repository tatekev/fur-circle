#!/usr/bin/env python3
"""
Fur Circle - unit economics & bot-attack stress test (PetFinder.my "AI Fur Good" entry).

DATA STATUS: SYNTHETIC benchmark. Every number produced here is computed by this script
from the v1 synthetic datasets (ml/data/synthetic_*.csv, regenerated deterministically by
ml/synth.py with the same seed) and the exported v1 models (ml/artifacts/model_bundle.json).
Nothing here is real PetFinder.my donation, donor or engagement data. Treat all results as
SYNTHETIC benchmark results until the official Kaggle starter data is downloaded after
Kevin joins the competition.

What it computes
  (a) ML-personalized ask optimization on the holdout donor sessions: choose the ask in
      RM [10, 20, 30, 50, 100, 200] maximizing ask * P(donate | session, ask), scored with the
      exported donor model, and compare expected RM per 1,000 sessions with static RM 30 and
      RM 50 asks. Outcomes are valued with the synthetic generator's true probabilities
      (counterfactual oracle), exactly as ml/train_and_eval.py does.
  (b) Bot-farm drain on the community sponsor pool (RM 0.50 per credited verified action,
      demo rules: credited only if bot score < 0.5, max 5 credited paws per supporter per day,
      RM 50 pool) under 10%, 25% and 50% bot-traffic regimes, using the holdout bot filter.
  (c) Monthly operating cost and margin per 1,000 / 10,000 / 100,000 active monthly users in
      Conservative / Base / High-engagement scenarios.

Outputs: ml/artifacts/economics.json, ml/artifacts/economics.md,
         ml/artifacts/figures/unit_economics.png
Run:  .venv/bin/python ml/economics.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

ML = Path(__file__).resolve().parent
ROOT = ML.parent
sys.path.insert(0, str(ML))
import synth  # noqa: E402

ART = ML / "artifacts"
FIG = ART / "figures"
DATA = ML / "data"
SEED = synth.SEED

DATA_STATUS = ("MIXED - donation, ask and bot-filter economics are SYNTHETIC benchmark results (ml/synth.py), because the "
               "official PetFinder.my starter data contains no donation, ask or bot logs. The listing-priority section "
               "uses the adoption_priority model trained on REAL official PetFinder.my adoption data (14,993 profiles). "
               "Scenario activity rates, FX and paid-hosting sensitivity are assumptions.")

# ----------------------------------------------------------------------------- assumptions
ASKS_REQUESTED = [10, 20, 30, 50, 100, 200]      # grid requested for this analysis
ASKS_V1_DEMO = [5, 10, 20, 30, 50, 100]          # grid the v1 demo / metrics.json use
TRAINED_ASKS = [5, 10, 20, 30, 50, 100]          # asks that appear in the synthetic training data

CREDIT_MYR = 0.50            # demo PAW_VALUE: sponsor credit per verified engagement action
DAILY_CAP_PAWS = 5           # demo DAILY_CAP: credited paws per supporter per day
POOL_MYR = 50.0              # demo POOL_START: sponsor pool per campaign (per day in the demo)
CREDIT_THRESHOLD = 0.5       # demo verifyAction: bot score < 0.5 -> credited
BLOCK_THRESHOLD = 0.85       # demo verifyAction: >= 0.85 -> blocked, 0.5-0.85 -> review (no credit)
BOT_REGIMES = [0.10, 0.25, 0.50]
POOL_HORIZON_DAYS = 30       # ASSUMPTION: sponsor pool RM 50 per campaign per day, over 30 days

# ASSUMPTIONS for monthly activity per active monthly user (AMU). Not measured; scenario inputs.
SCENARIOS = {
    "conservative": {"donor_sessions_per_user": 1.0, "community_actions_per_user": 4.0,
                     "premium_purchases_per_user": 0.01, "bot_share_of_actions": 0.10},
    "base": {"donor_sessions_per_user": 2.0, "community_actions_per_user": 10.0,
             "premium_purchases_per_user": 0.03, "bot_share_of_actions": 0.10},
    "high_engagement": {"donor_sessions_per_user": 4.0, "community_actions_per_user": 20.0,
                        "premium_purchases_per_user": 0.06, "bot_share_of_actions": 0.25},
}
USER_SCALES = [1000, 10000, 100000]
PREMIUM_PRICE_MYR = 6.0      # demo premium story card price
SPONSOR_POOL_PER_CAMPAIGN_MONTH_MYR = POOL_MYR * POOL_HORIZON_DAYS   # RM 1,500 ASSUMPTION
CAMPAIGNS_PER_1000_USERS = 5.0  # ASSUMPTION: 5 active sponsored campaigns per 1,000 AMU

# Payment fees: published public Malaysian gateway benchmark ranges quoted in the task brief.
# Labeled as benchmarks, not a contracted rate.
FPX_FEE_LOW, FPX_FEE_HIGH = 1.00, 1.50     # RM flat per FPX transaction
CARD_PCT, CARD_FIXED = 0.03, 1.00          # card: ~3% + RM 1.00
FPX_SHARE = 0.70                           # ASSUMPTION: 70% of payments via FPX, 30% by card

# FX: explicit reference rate ASSUMPTION (not a live quote; update before submission).
MYR_PER_USD = 4.20


# ----------------------------------------------------------------------------- bundle inference
def bundle_matrix(df: pd.DataFrame, b: dict) -> np.ndarray:
    """Reproduce Prep.transform (+ add_derived) from model_bundle.json."""
    df = df.copy()
    prep = b["prep"]
    if b.get("derived_features") and "log_ask" in b["derived_features"]:
        la = np.log(pd.to_numeric(df["ask_amount_myr"], errors="coerce").astype(float) / 10.0)
        df["log_ask"] = la
        df["log_ask_x_returning"] = la * pd.to_numeric(df["returning_supporter"], errors="coerce").astype(float)
        df["log_ask_x_log_prior_gift"] = la * np.log1p(pd.to_numeric(df["avg_prior_gift_myr"], errors="coerce").astype(float))
    cols = []
    for c in prep["numeric"]:
        cols.append(pd.to_numeric(df[c], errors="coerce").astype(float).fillna(prep["medians"][c]).to_numpy())
    for c in prep["categorical"]:
        vals = df[c].astype("object").where(df[c].notna(), "missing").astype(str).to_numpy()
        for lv in prep["levels"][c]:
            cols.append((vals == lv).astype(float))
    return np.column_stack(cols)


def _gbdt_values(X: np.ndarray, nodes: list) -> np.ndarray:
    """Leaf value of one exported tree for every row (vectorized tree walk)."""
    k = np.zeros(len(X), dtype=int)
    out = np.zeros(len(X), dtype=float)
    pending = np.ones(len(X), dtype=bool)
    while pending.any():
        for node_id in np.unique(k[pending]):
            nd = nodes[int(node_id)]
            sel = pending & (k == node_id)
            if "v" in nd:
                out[sel] = nd["v"]
                pending[sel] = False
            else:
                idx = np.where(sel)[0]
                left = X[idx, nd["f"]] <= nd["t"]
                k[idx[left]] = nd["l"]
                k[idx[~left]] = nd["r"]
    return out


def bundle_predict(df: pd.DataFrame, b: dict) -> np.ndarray:
    """Score rows with an exported model exactly as demo/model.js does."""
    X = bundle_matrix(df, b)
    m = b["model"]
    if b["model_type"] == "logistic_regression":
        z = m["intercept"] + ((X - np.array(m["mean"])) / np.array(m["scale"])) @ np.array(m["coef"])
        return 1.0 / (1.0 + np.exp(-z))
    if b["model_type"] == "numpy_gbdt_exportable":
        F = np.full(len(X), m["init"], dtype=float)
        for nodes in m["trees"]:
            F += m["learning_rate"] * _gbdt_values(X, nodes)
        return 1.0 / (1.0 + np.exp(-F))
    raise ValueError(b["model_type"])


def load_bundle() -> dict:
    return json.loads((ART / "model_bundle.json").read_text())


def bundle_parity_check(bundle: dict) -> dict:
    """Exported bundle vs the Python parity vectors saved by train_and_eval.py."""
    parity = json.loads((ART / "parity_vectors.json").read_text())
    out = {}
    for task, pv in parity.items():
        rows = pd.DataFrame(pv["rows"])
        p = bundle_predict(rows, bundle[task])
        d = float(np.max(np.abs(p - np.array(pv["python_proba"]))))
        out[task] = {"rows": len(rows), "max_abs_diff_vs_training_python": d, "within_1e-6": bool(d <= 1e-6)}
    return out


def holdout_split(df: pd.DataFrame, target: str):
    """Same 80/20 stratified holdout as ml/train_and_eval.py run_task."""
    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED,
                                           stratify=df[target])
    return idx_train, idx_test


# ----------------------------------------------------------------------------- (a) ask optimization
def _donor_oracle(rows: pd.DataFrame, true_p: np.ndarray, asks):
    sens = rows["latent_ask_sensitivity_DO_NOT_USE_AS_FEATURE"].to_numpy(dtype=float)
    shown = rows["ask_amount_myr"].to_numpy(dtype=float)
    base_logit = np.log(true_p / (1 - true_p)) - (-sens * np.log(shown / 10.0))
    return np.column_stack([1 / (1 + np.exp(-(base_logit - sens * np.log(a / 10.0)))) for a in asks])


def _model_p_by_ask(rows, bundle, asks):
    cols = []
    for a in asks:
        tmp = rows.copy()
        tmp["ask_amount_myr"] = a
        cols.append(bundle_predict(tmp, bundle))
    return np.column_stack(cols)


def _boot_ratio(num, den, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        ii = rng.integers(0, len(num), len(num))
        vals.append(num[ii].mean() / den[ii].mean() - 1)
    return [float(np.percentile(vals, 2.5)) * 100, float(np.percentile(vals, 97.5)) * 100]


def donor_policy_arrays(bundle):
    """Holdout rows and per-session policy outcomes on the requested grid (used by unit economics)."""
    don = pd.read_csv(DATA / "synthetic_donor_sessions.csv")
    _, p_true_all = synth.make_donor_sessions()
    _, test_idx = holdout_split(don, "donated")
    rows = don.iloc[test_idx].reset_index(drop=True)
    return rows, p_true_all[test_idx]


def ask_optimization(bundle: dict) -> dict:
    rows, true_p = donor_policy_arrays(bundle)
    n = len(rows)
    ar = np.arange(n)
    db = bundle["donor_conversion"]

    def evaluate(asks):
        asks = np.array(asks, dtype=float)
        oracle = _donor_oracle(rows, true_p, asks)
        mp = _model_p_by_ask(rows, db, asks)
        choice = (mp * asks).argmax(axis=1)
        gain = oracle[ar, choice] * asks[choice]
        conv = oracle[ar, choice]
        res = {"ask_grid_myr": [int(a) for a in asks], "holdout_sessions": int(n),
               "personalized": {
                   "expected_myr_per_session": float(gain.mean()),
                   "expected_rm_per_1000_sessions": float(gain.mean() * 1000),
                   "conversion_rate": float(conv.mean()),
                   "ask_mix": {str(int(a)): float((asks[choice] == a).mean()) for a in asks}},
               "fixed": {}}
        for j, a in enumerate(asks):
            res["fixed"][str(int(a))] = {"expected_myr_per_session": float((oracle[:, j] * a).mean()),
                                         "expected_rm_per_1000_sessions": float((oracle[:, j] * a).mean() * 1000),
                                         "conversion_rate": float(oracle[:, j].mean())}
        best_j = int(np.argmax([oracle[:, j].mean() * a for j, a in enumerate(asks)]))
        res["best_fixed_ask_myr"] = int(asks[best_j])
        ob = (oracle * asks).argmax(axis=1)
        res["oracle_best_personalized_rm_per_1000_sessions"] = float((oracle[ar, ob] * asks[ob]).mean() * 1000)
        comps = {}
        for name, a_ref in [("static_rm30", 30), ("static_rm50", 50), ("best_fixed", int(asks[best_j]))]:
            j = int(np.where(asks == a_ref)[0][0])
            g = oracle[:, j] * asks[j]
            comps[name] = {
                "ask_myr": int(asks[j]),
                "fixed_rm_per_1000_sessions": float(g.mean() * 1000),
                "lift_rm_per_1000_sessions": float((gain.mean() - g.mean()) * 1000),
                "lift_pct": float((gain.mean() / g.mean() - 1) * 100),
                "lift_pct_bootstrap_95ci": _boot_ratio(gain, g),
            }
        res["comparisons"] = comps
        return res

    requested = evaluate(ASKS_REQUESTED)
    v1 = evaluate(ASKS_V1_DEMO)
    metrics = json.loads((ART / "metrics.json").read_text())
    v1_ref = metrics["donor_ask_personalization_synthetic_oracle"]
    v1_check = {
        "metrics_json_personalized_myr_per_visit": v1_ref["expected_myr_per_visit_personalized"],
        "recomputed_personalized_myr_per_visit": v1["personalized"]["expected_myr_per_session"],
        "abs_diff": abs(v1_ref["expected_myr_per_visit_personalized"] - v1["personalized"]["expected_myr_per_session"]),
    }
    v1_check["matches_metrics_json"] = bool(v1_check["abs_diff"] < 1e-9)
    extrap = requested["personalized"]["ask_mix"].get("200", 0.0)
    return {
        "data_status": DATA_STATUS,
        "method": ("For each holdout donor session the exported donor_conversion model scores every ask in the "
                   "grid; the ask maximizing ask * P(donate|session, ask) is chosen. Expected RM is valued with "
                   "the synthetic generator's true P(donate|session, ask) (counterfactual oracle), assuming the "
                   "donor gives exactly the suggested ask if they donate (same simplification as v1)."),
        "requested_grid": requested,
        "v1_demo_grid": v1,
        "v1_consistency_check": v1_check,
        "extrapolation_note": (f"RM 200 is outside the asks present in the synthetic training data (5-100). "
                               f"{extrap:.1%} of holdout sessions are assigned RM 200 by the requested-grid policy; "
                               "its value relies on the model's log-ask trend extrapolating."),
        "share_assigned_rm200": extrap,
    }


# ----------------------------------------------------------------------------- (b) bot stress test
def _allocate_with_caps(order, account_day, eligible, credit, daily_cap, pool_total):
    """Walk actions in arrival order; credit eligible actions subject to per-account daily cap and pool."""
    paid_count = {}
    remaining = pool_total
    paid = np.zeros(len(order), dtype=float)
    for i in order:
        if not eligible[i] or remaining <= 1e-12:
            continue
        key = account_day[i]
        if paid_count.get(key, 0) >= daily_cap:
            continue
        amt = min(credit, remaining)
        paid[i] = amt
        remaining -= amt
        paid_count[key] = paid_count.get(key, 0) + 1
    return paid


def bot_stress(bundle: dict, n_sims: int = 200) -> dict:
    eng_csv = pd.read_csv(DATA / "synthetic_engagement_events.csv")
    eng, true_bot_all = synth.make_engagement_events()
    assert (eng["event_id"].to_numpy() == eng_csv["event_id"].to_numpy()).all()
    _, test_idx = holdout_split(eng_csv, "is_bot")
    te = eng_csv.iloc[test_idx].reset_index(drop=True)
    y_lab = te["is_bot"].to_numpy()
    y_true = true_bot_all[test_idx]
    p = bundle_predict(te, bundle["bot_filter"])
    auc_lab = float(roc_auc_score(y_lab, p))
    auc_true = float(roc_auc_score(y_true, p))

    credited = p < CREDIT_THRESHOLD
    flagged = ~credited
    human = y_true == 0
    bot = y_true == 1

    def rates(flag):
        tp = float((flag & bot).sum()); fp = float((flag & human).sum())
        fn = float((~flag & bot).sum()); tn = float((~flag & human).sum())
        return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                "false_positive_rate_on_real_humans": fp / max(fp + tn, 1),
                "human_actions_flagged": int(fp), "human_actions": int(fp + tn),
                "bot_actions_caught": int(tp), "bot_actions": int(tp + fn)}

    op = rates(flagged)
    op_block_only = rates(p >= BLOCK_THRESHOLD)
    op_label = {
        "precision": float((flagged & (y_lab == 1)).sum() / max(flagged.sum(), 1)),
        "recall": float((flagged & (y_lab == 1)).sum() / max((y_lab == 1).sum(), 1)),
        "false_positive_rate_on_label_humans": float((flagged & (y_lab == 0)).sum() / max((y_lab == 0).sum(), 1)),
    }
    fpr_c, tpr_c, thr = roc_curve(y_true, p)
    step = max(1, len(thr) // 40)
    roc_points = [{"threshold": float(t), "fpr": float(f), "tpr": float(r)}
                  for f, r, t in zip(fpr_c[::step], tpr_c[::step], thr[::step]) if np.isfinite(t)]
    sweep = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.85]:
        r = rates(p >= t)
        sweep.append({"flag_if_score_at_least": t, "precision": r["precision"], "recall": r["recall"],
                      "false_positive_rate_on_real_humans": r["false_positive_rate_on_real_humans"]})

    base_bot_share = float(bot.mean())
    regimes = {}
    for share in BOT_REGIMES:
        w = np.where(bot, share / base_bot_share, (1 - share) / (1 - base_bot_share)).astype(float)
        w = w / w.sum() * 1000.0
        bots_1k = float(w[bot].sum()); humans_1k = float(w[human].sum())
        bot_credited_filter = float(w[bot & credited].sum())
        human_credited_filter = float(w[human & credited].sum())
        drain_no = bots_1k * CREDIT_MYR
        drain_with = bot_credited_filter * CREDIT_MYR
        human_withheld = (humans_1k - human_credited_filter) * CREDIT_MYR
        tp = float(w[bot & flagged].sum()); fp = float(w[human & flagged].sum())
        regimes[f"{int(share * 100)}pct_bots"] = {
            "bot_share_of_actions": share,
            "bot_actions_per_1000": bots_1k, "human_actions_per_1000": humans_1k,
            "precision_at_operating_point": tp / max(tp + fp, 1),
            "recall_at_operating_point": tp / max(bots_1k, 1e-12),
            "false_positive_rate_on_real_humans": fp / max(humans_1k, 1e-12),
            "bot_drain_rm_per_1000_no_filter": drain_no,
            "bot_drain_rm_per_1000_with_filter": drain_with,
            "rm_bot_drain_prevented_per_1000": drain_no - drain_with,
            "human_credit_withheld_rm_per_1000_false_positives": human_withheld,
            "net_rm_protected_per_1000_actions": (drain_no - drain_with) - human_withheld,
            "share_of_paid_credit_going_to_bots_no_filter": bots_1k / 1000.0,
            "share_of_paid_credit_going_to_bots_with_filter":
                bot_credited_filter / max(bot_credited_filter + human_credited_filter, 1e-12),
        }

    # capped campaign-pool simulation using the demo rules
    rng = np.random.default_rng(SEED + 7)
    human_rows = np.where(human)[0]
    bot_rows = np.where(bot)[0]
    HUMAN_ACTIONS_PER_DAY = 2      # ASSUMPTION
    BOT_ACTIONS_PER_DAY = 20       # ASSUMPTION: a farm account acts far more often
    HUMAN_ACTIONS_DAY = 60         # ASSUMPTION: human actions per campaign per day
    pool_total = POOL_MYR * POOL_HORIZON_DAYS
    capped = {}
    for share in BOT_REGIMES:
        bot_actions_day = HUMAN_ACTIONS_DAY * share / (1 - share)
        acc = {k: [] for k in ["nf_bot", "nf_human", "f_bot", "f_human", "nf_total", "f_total", "fp_cost_botfree"]}
        for _ in range(n_sims):
            nh = int(round(HUMAN_ACTIONS_DAY * POOL_HORIZON_DAYS))
            nb = int(round(bot_actions_day * POOL_HORIZON_DAYS))
            hi = rng.choice(human_rows, nh, replace=True)
            bi = rng.choice(bot_rows, nb, replace=True)
            idx = np.concatenate([hi, bi])
            is_bot_a = np.concatenate([np.zeros(nh, bool), np.ones(nb, bool)])
            cred = credited[idx]
            day = rng.integers(0, POOL_HORIZON_DAYS, nh + nb)
            n_h_acc = max(1, math.ceil(nh / (HUMAN_ACTIONS_PER_DAY * POOL_HORIZON_DAYS)))
            n_b_acc = max(1, math.ceil(nb / (BOT_ACTIONS_PER_DAY * POOL_HORIZON_DAYS)))
            acct = np.concatenate([rng.integers(0, n_h_acc, nh), rng.integers(0, n_b_acc, nb) + 10**6])
            key = day * 10**7 + acct
            order = np.lexsort((rng.random(len(idx)), day))
            paid_nf = _allocate_with_caps(order, key, np.ones(len(idx), bool), CREDIT_MYR, DAILY_CAP_PAWS, pool_total)
            paid_f = _allocate_with_caps(order, key, cred, CREDIT_MYR, DAILY_CAP_PAWS, pool_total)
            hmask = ~is_bot_a
            order_h = order[hmask[order]]
            paid_h0 = _allocate_with_caps(order_h, key, np.ones(len(idx), bool), CREDIT_MYR, DAILY_CAP_PAWS, pool_total)
            paid_h1 = _allocate_with_caps(order_h, key, cred, CREDIT_MYR, DAILY_CAP_PAWS, pool_total)
            acc["nf_bot"].append(paid_nf[is_bot_a].sum()); acc["nf_human"].append(paid_nf[hmask].sum())
            acc["f_bot"].append(paid_f[is_bot_a].sum()); acc["f_human"].append(paid_f[hmask].sum())
            acc["nf_total"].append(paid_nf.sum()); acc["f_total"].append(paid_f.sum())
            acc["fp_cost_botfree"].append(paid_h0.sum() - paid_h1.sum())
        m = {k: float(np.mean(v)) for k, v in acc.items()}
        capped[f"{int(share * 100)}pct_bots"] = {
            "bot_share_of_actions": share,
            "pool_rm_per_campaign_horizon": pool_total,
            "horizon_days": POOL_HORIZON_DAYS,
            "simulations": n_sims,
            "paid_to_bots_rm_no_filter": m["nf_bot"],
            "paid_to_humans_rm_no_filter": m["nf_human"],
            "paid_to_bots_rm_with_filter": m["f_bot"],
            "paid_to_humans_rm_with_filter": m["f_human"],
            "bot_drain_prevented_rm": m["nf_bot"] - m["f_bot"],
            "extra_rm_reaching_humans_due_to_filter": m["f_human"] - m["nf_human"],
            "human_rm_lost_to_false_positives_in_bot_free_world": m["fp_cost_botfree"],
            "bot_share_of_pool_no_filter": m["nf_bot"] / max(m["nf_total"], 1e-12),
            "bot_share_of_pool_with_filter": m["f_bot"] / max(m["f_total"], 1e-12),
        }

    return {
        "data_status": DATA_STATUS,
        "holdout_events": int(len(te)),
        "holdout_true_bot_share": base_bot_share,
        "holdout_labeled_bot_share": float(y_lab.mean()),
        "label_note": "Generator flips ~3% of labels; 'real humans' = generator's true (pre-noise) human events.",
        "holdout_roc_auc_vs_observed_labels": auc_lab,
        "holdout_roc_auc_vs_true_bot": auc_true,
        "operating_point": {
            "rule": ("demo verifyAction: credited only if bot score < 0.5; 0.5-0.85 held for review; "
                     ">= 0.85 blocked. Review and blocked earn no credit."),
            "credit_threshold": CREDIT_THRESHOLD,
            "vs_true_bot": op,
            "vs_observed_labels": op_label,
            "block_threshold_only_0.85_vs_true_bot": op_block_only,
        },
        "threshold_sweep_vs_true_bot": sweep,
        "roc_curve_points_vs_true_bot": roc_points,
        "credit_rules": {"rm_per_credited_action": CREDIT_MYR,
                         "daily_cap_credited_paws_per_supporter": DAILY_CAP_PAWS,
                         "pool_rm_per_campaign_day": POOL_MYR},
        "per_1000_actions_uncapped": regimes,
        "capped_campaign_pool_simulation": capped,
        "capped_simulation_assumptions": {
            "human_actions_per_human_account_per_day": HUMAN_ACTIONS_PER_DAY,
            "bot_actions_per_farm_account_per_day": BOT_ACTIONS_PER_DAY,
            "human_actions_per_campaign_day": HUMAN_ACTIONS_DAY,
            "arrival": "random order within each day; RM 50 daily pool accumulated over the horizon",
            "note": "ASSUMPTIONS, not measured. Sampled with replacement from holdout human/bot events.",
        },
    }


# ----------------------------------------------------------------------------- (c) unit economics
def _fee_per_txn(amount, rail):
    if rail == "fpx_low":
        return FPX_FEE_LOW
    if rail == "fpx_high":
        return FPX_FEE_HIGH
    if rail == "card":
        return CARD_PCT * amount + CARD_FIXED
    return FPX_SHARE * (FPX_FEE_LOW + FPX_FEE_HIGH) / 2 + (1 - FPX_SHARE) * (CARD_PCT * amount + CARD_FIXED)


def unit_economics(ask: dict, bot: dict, bundle: dict) -> dict:
    rows, true_p = donor_policy_arrays(bundle)
    grid = np.array(ASKS_REQUESTED, float)
    oracle = _donor_oracle(rows, true_p, grid)
    mp = _model_p_by_ask(rows, bundle["donor_conversion"], grid)
    choice = (mp * grid).argmax(axis=1)
    ar = np.arange(len(rows))
    p_conv_i = oracle[ar, choice]
    ask_i = grid[choice]
    donations_per_session = float(p_conv_i.mean())
    gross_session = float(np.mean(p_conv_i * ask_i))
    fee_session = {rail: float(np.mean(p_conv_i * np.array([_fee_per_txn(a, rail) for a in ask_i])))
                   for rail in ["blended", "fpx_low", "fpx_high", "card"]}
    avg_gift = gross_session / donations_per_session
    fixed_session = {}
    for a in (30, 50):
        j = int(np.where(grid == a)[0][0])
        fixed_session[a] = {"gross": float(oracle[:, j].mean() * a), "donations": float(oracle[:, j].mean()),
                            "fee_blended": float(oracle[:, j].mean() * _fee_per_txn(a, "blended"))}

    bundle_kb = (ART / "model_bundle.json").stat().st_size / 1024
    hosting = {
        "inference_usd_per_month": 0.0,
        "inference_note": (f"model_bundle.json is {bundle_kb:.1f} KB and is scored client-side in JavaScript; "
                           "no ML server or paid AI API."),
        "static_hosting_free_tier_usd_per_month": 0.0,
        "static_hosting_note": "Cloudflare Pages / GitHub Pages free tier: USD 0.00/month.",
        "paid_tier_estimate_usd_per_month_at_100k_users": 5.0,
        "paid_tier_note": ("ASSUMPTION / transparent sensitivity only: USD 5.00 per month flat if a paid hosting "
                           "plan were chosen at 100k users. Not a vendor quote; the free tier is the plan."),
    }
    out = {"data_status": DATA_STATUS, "assumptions": {
        "scenarios_monthly_per_active_user": SCENARIOS,
        "scenario_note": "Activity rates are ASSUMPTIONS for planning, not measured usage.",
        "premium_price_myr": PREMIUM_PRICE_MYR,
        "sponsor_pool_rm_per_campaign_month": SPONSOR_POOL_PER_CAMPAIGN_MONTH_MYR,
        "campaigns_per_1000_users": CAMPAIGNS_PER_1000_USERS,
        "sponsor_note": "Sponsor pool unlocked = min(available pool, human actions x RM 0.50); bot actions unlock nothing after filtering (simplification).",
        "payment_fee_benchmarks": {"fpx_flat_rm": [FPX_FEE_LOW, FPX_FEE_HIGH], "card": "3% + RM 1.00",
                                   "label": "published public gateway benchmarks (ranges given for this analysis), not contracted rates",
                                   "assumed_fpx_share": FPX_SHARE,
                                   "blended": "70% FPX at RM 1.25 midpoint + 30% card at 3% + RM 1.00"},
        "fx_reference": {"myr_per_usd": MYR_PER_USD, "label": "explicit reference-rate ASSUMPTION, not a live quote"},
        "donation_value_source": "holdout expected RM per donor session, requested ask grid, synthetic oracle",
    }, "model_bundle_kb": bundle_kb, "hosting_and_inference": hosting,
        "per_donor_session": {"personalized_gross_rm": gross_session,
                              "personalized_donations": donations_per_session,
                              "personalized_avg_gift_rm_if_donated": avg_gift,
                              "personalized_fee_rm": fee_session,
                              "static": {str(k): v for k, v in fixed_session.items()}},
        "results": {}}

    bot_reg = bot["per_1000_actions_uncapped"]
    for sname, sc in SCENARIOS.items():
        out["results"][sname] = {}
        share_key = f"{int(sc['bot_share_of_actions'] * 100)}pct_bots"
        net_prot_1k = bot_reg[share_key]["net_rm_protected_per_1000_actions"]
        for users in USER_SCALES:
            sessions = users * sc["donor_sessions_per_user"]
            donations = sessions * donations_per_session
            gross_don = sessions * gross_session
            fee_don = sessions * fee_session["blended"]
            premium_n = users * sc["premium_purchases_per_user"]
            gross_prem = premium_n * PREMIUM_PRICE_MYR
            fee_prem = premium_n * _fee_per_txn(PREMIUM_PRICE_MYR, "blended")
            actions = users * sc["community_actions_per_user"]
            pool_avail = SPONSOR_POOL_PER_CAMPAIGN_MONTH_MYR * CAMPAIGNS_PER_1000_USERS * users / 1000
            credited_value = actions * (1 - sc["bot_share_of_actions"]) * CREDIT_MYR
            sponsor_gross = min(pool_avail, credited_value)
            gross = gross_don + gross_prem + sponsor_gross
            fees = fee_don + fee_prem
            host_rm = 0.0
            paid_tier_usd = hosting["paid_tier_estimate_usd_per_month_at_100k_users"] if users >= 100000 else 0.0
            net = gross - fees - host_rm
            out["results"][sname][str(users)] = {
                "active_monthly_users": users,
                "donor_sessions": sessions,
                "expected_donations": donations,
                "gross_rm_donations_personalized": gross_don,
                "gross_rm_donations_static_rm30": sessions * fixed_session[30]["gross"],
                "gross_rm_donations_static_rm50": sessions * fixed_session[50]["gross"],
                "gross_rm_premium_story_cards": gross_prem,
                "gross_rm_sponsor_pool_unlocked": sponsor_gross,
                "sponsor_pool_available_rm": pool_avail,
                "gross_rm_raised_total": gross,
                "payment_fees_rm_blended": fees,
                "payment_fees_rm_if_all_fpx_low": sessions * fee_session["fpx_low"] + premium_n * FPX_FEE_LOW,
                "payment_fees_rm_if_all_fpx_high": sessions * fee_session["fpx_high"] + premium_n * FPX_FEE_HIGH,
                "payment_fees_rm_if_all_card": sessions * fee_session["card"] + premium_n * _fee_per_txn(PREMIUM_PRICE_MYR, "card"),
                "hosting_plus_inference_rm": host_rm,
                "hosting_plus_inference_usd": 0.0,
                "paid_tier_sensitivity_hosting_usd": paid_tier_usd,
                "paid_tier_sensitivity_hosting_rm": paid_tier_usd * MYR_PER_USD,
                "net_rm_reaching_petfinder_shelters_rescuers": net,
                "net_rm_after_fees_pct_of_gross": net / gross * 100 if gross else float("nan"),
                "platform_cost_as_pct_of_gross": host_rm / gross * 100 if gross else float("nan"),
                "gross_usd": gross / MYR_PER_USD,
                "payment_fees_usd": fees / MYR_PER_USD,
                "net_usd": net / MYR_PER_USD,
                "bot_filter_net_rm_protected_on_these_actions": actions / 1000 * net_prot_1k,
                "bot_regime_used": share_key,
            }
    return out


# ----------------------------------------------------------------------------- outputs
def _fmt(x, d=2):
    return f"{x:,.{d}f}"


def write_markdown(res: dict) -> str:
    a = res["ask_optimization"]["requested_grid"]
    L = ["# Fur Circle - unit economics & bot-attack stress test", "",
         f"**DATA STATUS: {DATA_STATUS}**", "",
         "## (a) ML-personalized ask vs static asks (holdout donor sessions)", "",
         f"Holdout sessions: {a['holdout_sessions']}. Ask grid RM {a['ask_grid_myr']}.", "",
         "| Policy | Expected RM per session | Expected RM per 1,000 sessions | Conversion |", "|---|---|---|---|"]
    p = a["personalized"]
    L.append(f"| ML-personalized | {p['expected_myr_per_session']:.4f} | {_fmt(p['expected_rm_per_1000_sessions'])} | {p['conversion_rate']:.4f} |")
    for k, v in a["fixed"].items():
        L.append(f"| Static RM {k} | {v['expected_myr_per_session']:.4f} | {_fmt(v['expected_rm_per_1000_sessions'])} | {v['conversion_rate']:.4f} |")
    L += ["", "| Comparison | Lift RM per 1,000 sessions | Lift % | Bootstrap 95% CI |", "|---|---|---|---|"]
    for k, v in a["comparisons"].items():
        ci = v["lift_pct_bootstrap_95ci"]
        L.append(f"| Personalized vs {k.replace('_', ' ')} (RM {v['ask_myr']}) | {_fmt(v['lift_rm_per_1000_sessions'])} | "
                 f"{v['lift_pct']:.2f}% | [{ci[0]:.2f}%, {ci[1]:.2f}%] |")
    L += ["", f"Personalized ask mix: {json.dumps({k: round(v, 4) for k, v in p['ask_mix'].items()})}", "",
          res["ask_optimization"]["extrapolation_note"], "",
          f"v1 demo grid RM {res['ask_optimization']['v1_demo_grid']['ask_grid_myr']} consistency check vs metrics.json: "
          f"matches = {res['ask_optimization']['v1_consistency_check']['matches_metrics_json']}.", ""]
    b = res["bot_stress_test"]
    op = b["operating_point"]["vs_true_bot"]
    L += ["## (b) Bot-farm stress test on the community sponsor pool", "",
          f"Holdout events: {b['holdout_events']}; ROC-AUC vs observed labels {b['holdout_roc_auc_vs_observed_labels']:.4f}, "
          f"vs true bot {b['holdout_roc_auc_vs_true_bot']:.4f}.",
          f"Operating point: {b['operating_point']['rule']}",
          f"Precision {op['precision']:.4f}, recall {op['recall']:.4f}, false-positive rate on real humans "
          f"{op['false_positive_rate_on_real_humans']:.4f} ({op['human_actions_flagged']} of {op['human_actions']} true-human holdout actions).", "",
          "Per 1,000 actions, uncapped per-action accounting (RM 0.50 per credited action):", "",
          "| Bot share | Precision | Recall | FPR humans | Bot drain, no filter (RM) | Bot drain, filter (RM) | Human credit withheld (RM) | Net RM protected |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in b["per_1000_actions_uncapped"].items():
        L.append(f"| {v['bot_share_of_actions']:.0%} | {v['precision_at_operating_point']:.3f} | {v['recall_at_operating_point']:.3f} | "
                 f"{v['false_positive_rate_on_real_humans']:.3f} | {_fmt(v['bot_drain_rm_per_1000_no_filter'])} | "
                 f"{_fmt(v['bot_drain_rm_per_1000_with_filter'])} | {_fmt(v['human_credit_withheld_rm_per_1000_false_positives'])} | "
                 f"{_fmt(v['net_rm_protected_per_1000_actions'])} |")
    L += ["", f"Capped campaign-pool simulation (RM {POOL_MYR:.0f}/day pool, {DAILY_CAP_PAWS}-paw daily cap per supporter, "
          f"{POOL_HORIZON_DAYS} days; assumptions in economics.json):", "",
          "| Bot share | Paid to bots, no filter (RM) | Paid to bots, filter (RM) | Bot drain prevented (RM) | Extra RM reaching humans | Bot share of pool, no filter | Bot share of pool, filter |",
          "|---|---|---|---|---|---|---|"]
    for k, v in b["capped_campaign_pool_simulation"].items():
        L.append(f"| {v['bot_share_of_actions']:.0%} | {_fmt(v['paid_to_bots_rm_no_filter'])} | {_fmt(v['paid_to_bots_rm_with_filter'])} | "
                 f"{_fmt(v['bot_drain_prevented_rm'])} | {_fmt(v['extra_rm_reaching_humans_due_to_filter'])} | "
                 f"{v['bot_share_of_pool_no_filter']:.1%} | {v['bot_share_of_pool_with_filter']:.1%} |")
    u = res["unit_economics"]
    L += ["", "## (c) Monthly operating cost and margin", "",
          f"Inference USD 0.00 (model bundle {u['model_bundle_kb']:.1f} KB, client-side). Static hosting USD 0.00/month on free tier. "
          f"Paid-tier sensitivity at 100k users: USD {u['hosting_and_inference']['paid_tier_estimate_usd_per_month_at_100k_users']:.2f}/month (assumption). "
          f"FX reference assumption: {MYR_PER_USD:.2f} MYR per USD. Payment fees: FPX RM 1.00-1.50 flat or card ~3% + RM 1.00 "
          "(published public gateway benchmarks); blended = 70% FPX at RM 1.25 + 30% card.", "",
          "| Scenario | Users | Gross RM raised | of which donations | premium | sponsor pool | Payment fees RM | Hosting+inference RM | Net RM to PetFinder.my / shelters / rescuers | Net USD | Net % of gross |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, d in u["results"].items():
        for n, v in d.items():
            L.append(f"| {s} | {int(n):,} | {_fmt(v['gross_rm_raised_total'])} | {_fmt(v['gross_rm_donations_personalized'])} | "
                     f"{_fmt(v['gross_rm_premium_story_cards'])} | {_fmt(v['gross_rm_sponsor_pool_unlocked'])} | "
                     f"{_fmt(v['payment_fees_rm_blended'])} | {_fmt(v['hosting_plus_inference_rm'])} | "
                     f"{_fmt(v['net_rm_reaching_petfinder_shelters_rescuers'])} | {_fmt(v['net_usd'])} | {v['net_rm_after_fees_pct_of_gross']:.1f}% |")
    L += ["", "Scenario activity rates are assumptions (see economics.json). Donation values come from the synthetic holdout.", ""]
    rp = res.get("real_listing_priority") or {}
    if rp.get("available"):
        L += ["", "## (d) Listing priority on REAL official PetFinder.my adoption data", "",
              f"Data: {rp['data']}. Target: {rp['target_definition']}.", "",
              f"Holdout: {rp['holdout_pets']} pets, split so no rescuer is in both train and holdout. "
              f"Holdout ROC-AUC {rp['holdout_roc_auc']:.4f}; top-decile lift {rp['top_decile_lift']:.2f}.", "",
              "| Predicted-risk quintile | n | mean predicted | observed slow-adoption rate |", "|---|---|---|---|"]
        for qq in rp["quintiles"]:
            L.append(f"| {qq['quintile']} | {qq['n']} | {qq['mean_pred']:.3f} | {qq['observed_rate']:.3f} |")
        if rp["not_adopted_100d_rate_top_quintile"] is not None:
            L += ["", f"Share not adopted within 100 days: {rp['not_adopted_100d_rate_bottom_quintile']:.1%} in the lowest predicted quintile "
                  f"vs {rp['not_adopted_100d_rate_top_quintile']:.1%} in the highest.", ""]
        L += [rp["interpretation"], ""]
    return "\n".join(L)


def make_figure(res: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = res["ask_optimization"]["requested_grid"]
    b = res["bot_stress_test"]["per_1000_actions_uncapped"]
    u = res["unit_economics"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    labels = ["ML\npersonalized"] + [f"RM {k}" for k in a["fixed"]]
    vals = [a["personalized"]["expected_rm_per_1000_sessions"]] + [v["expected_rm_per_1000_sessions"] for v in a["fixed"].values()]
    colors = ["#2f7d5b"] + ["#e6c9a8" if int(k) not in (30, 50) else "#d98b4a" for k in a["fixed"]]
    x = np.arange(len(labels))
    ax1.bar(x, vals, color=colors, width=0.72, label="Expected RM per 1,000 donor sessions")
    for xi, v in zip(x, vals):
        ax1.text(xi, v + 30, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_xlabel("Ask policy (static asks shown in RM)")
    ax1.set_ylabel("Expected RM raised per 1,000 donor sessions")
    c30 = a["comparisons"]["static_rm30"]["lift_pct"]
    c50 = a["comparisons"]["static_rm50"]["lift_pct"]
    ax1.set_title(f"ML ask optimization vs static asks\nvs static RM 30: {c30:+.1f}%    vs static RM 50: {c50:+.1f}%", fontsize=11)
    ax1.set_ylim(0, max(vals) * 1.35)
    ax1.grid(axis="y", alpha=0.3)

    # bot protection as an inset-style second axis is confusing; draw it as a small table-like annotation instead
    txt = "Bot filter, net RM protected\nper 1,000 community actions:\n" + "\n".join(
        f"  {v['bot_share_of_actions']:.0%} bots: RM {v['net_rm_protected_per_1000_actions']:,.1f}"
        f"  (recall {v['recall_at_operating_point']:.2f}, FPR {v['false_positive_rate_on_real_humans']:.3f})"
        for v in b.values())
    ax1.text(0.98, 0.97, txt, transform=ax1.transAxes, ha="right", va="top", fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.4", fc="#eef1f8", ec="#3b4f8a"))

    scen = list(u["results"].keys())
    xs = np.arange(len(scen))
    gross = [u["results"][s]["1000"]["gross_rm_raised_total"] for s in scen]
    fees = [u["results"][s]["1000"]["payment_fees_rm_blended"] for s in scen]
    net = [u["results"][s]["1000"]["net_rm_reaching_petfinder_shelters_rescuers"] for s in scen]
    w = 0.27
    ax2.bar(xs - w, gross, w, label="Expected gross RM raised", color="#d98b4a")
    ax2.bar(xs, net, w, label="Net RM reaching shelters (after payment fees)", color="#2f7d5b")
    ax2.bar(xs + w, fees, w, label="Payment processing fees (benchmark)", color="#b5533c")
    for xi, g, n_, f in zip(xs, gross, net, fees):
        ax2.text(xi - w, g, f"{g:,.0f}", ha="center", va="bottom", fontsize=8)
        ax2.text(xi, n_, f"{n_:,.0f}", ha="center", va="bottom", fontsize=8)
        ax2.text(xi + w, f, f"{f:,.0f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([s.replace("_", " ") for s in scen])
    ax2.set_ylabel("RM per month per 1,000 active monthly users")
    ax2.set_title("Monthly funds vs costs per 1,000 users\nHosting + inference = RM 0.00 (client-side models, static free tier)", fontsize=11)
    ax2.set_ylim(0, max(gross) * 1.32)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle("Fur Circle - donation and bot economics: SYNTHETIC benchmark (official data has no donation logs)\n"
                 "Listing priority uses REAL official PetFinder.my adoption data (see economics.md, section d)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _check_finite(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite value at {path}: {obj}")



def real_listing_priority() -> dict:
    """Real official PetFinder.my adoption data: how well the listing-priority model ranks
    pets that waited 31+ days or were never adopted (rescuer-grouped holdout)."""
    metrics = json.loads((ART / "metrics.json").read_text())
    r = metrics.get("real_data_tasks", {}).get("adoption_priority")
    if not r:
        return {"available": False}
    q = r["holdout_quintiles"]
    top = q[-1]
    bottom = q[0]
    na = r.get("holdout_not_adopted_100d_by_predicted_quintile", [])
    return {
        "available": True,
        "data": r["data"],
        "target_definition": r["target_definition"],
        "split": r["split"],
        "holdout_pets": r["n_holdout"],
        "base_rate_slow_adoption": r["positive_rate"],
        "holdout_roc_auc": r["holdout"]["roc_auc"],
        "top_decile_lift": r["holdout"]["top_decile_lift"],
        "observed_slow_rate_top_quintile": top["observed_rate"],
        "observed_slow_rate_bottom_quintile": bottom["observed_rate"],
        "not_adopted_100d_rate_top_quintile": na[-1]["not_adopted_100d_rate"] if na else None,
        "not_adopted_100d_rate_bottom_quintile": na[0]["not_adopted_100d_rate"] if na else None,
        "quintiles": q,
        "interpretation": ("Real PetFinder.my outcomes. Ranking listings by predicted slow adoption concentrates the pets "
                           "that actually waited. It does not measure donations: no donation amounts are in the official data."),
    }


def run_all(write: bool = True) -> dict:
    bundle = load_bundle()
    res = {
        "data_status": DATA_STATUS,
        "seed": SEED,
        "bundle_parity": bundle_parity_check(bundle),
        "ask_optimization": ask_optimization(bundle),
        "bot_stress_test": bot_stress(bundle),
    }
    res["unit_economics"] = unit_economics(res["ask_optimization"], res["bot_stress_test"], bundle)
    res["real_listing_priority"] = real_listing_priority()
    _check_finite(res)
    if write:
        ART.mkdir(parents=True, exist_ok=True)
        FIG.mkdir(parents=True, exist_ok=True)
        (ART / "economics.json").write_text(json.dumps(res, indent=2))
        (ART / "economics.md").write_text(write_markdown(res))
        make_figure(res, FIG / "unit_economics.png")
    return res


def main():
    res = run_all(write=True)
    print(write_markdown(res))
    print("bundle parity:", json.dumps(res["bundle_parity"]))
    print("written:", ART / "economics.json", ART / "economics.md", FIG / "unit_economics.png")


if __name__ == "__main__":
    main()

