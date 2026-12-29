"""
SYNTHETIC benchmark data generator for the Fur Circle prototype.

!!! ALL DATA PRODUCED HERE IS SYNTHETIC !!!
It is generated from documented assumptions (see DATA-CARD.md), NOT from real
PetFinder.my donations. The official starter datasets (PetFinder.my Adoption
Prediction, Pawpularity) require a Kaggle login + rules acceptance, which only
Kevin can do. Until then, every metric in this project measures how well the
models recover patterns we ourselves put into synthetic data.

The generator returns, alongside the observed tables, the TRUE latent
probabilities, so the pipeline can measure how close each model gets to the
best achievable (Bayes) performance on this synthetic world.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 20261225

SPECIES = ["Dog", "Cat"]
STATES = ["Selangor", "Kuala Lumpur", "Penang", "Johor", "Perak", "Sabah", "Sarawak", "Other"]
STATE_P = [0.30, 0.18, 0.10, 0.12, 0.08, 0.07, 0.05, 0.10]
HEALTH = ["Healthy", "Minor injury", "Recovering", "Chronic / special needs"]
ORG = ["Shelter", "Individual rescuer"]
PURPOSES = ["Vet bill", "Food", "Surgery", "Foster care", "Spay/neuter"]
CHANNELS = ["whatsapp", "facebook", "instagram", "direct", "email"]
DEVICES = ["mobile", "desktop"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_campaigns(n: int = 6000, seed: int = SEED):
    """Campaign-launch records. Target: reached funding goal within 30 days."""
    rng = np.random.default_rng(seed)
    species = rng.choice(SPECIES, n, p=[0.55, 0.45])
    age_months = np.clip(rng.gamma(2.0, 18.0, n), 1, 216).round()
    health = rng.choice(HEALTH, n, p=[0.45, 0.22, 0.20, 0.13])
    org_type = rng.choice(ORG, n, p=[0.45, 0.55])
    purpose = rng.choice(PURPOSES, n, p=[0.30, 0.22, 0.20, 0.13, 0.15])
    state = rng.choice(STATES, n, p=STATE_P)
    goal = np.exp(rng.normal(np.log(650), 0.65, n)).clip(80, 8000).round(-1)
    duration = rng.choice([7, 14, 21, 30, 45, 60], n, p=[0.08, 0.17, 0.15, 0.35, 0.15, 0.10])
    photos = np.clip(rng.poisson(3.0, n), 0, 12)
    desc_words = np.clip(rng.gamma(3.0, 45.0, n), 5, 600).round()
    has_video = rng.random(n) < 0.18
    updates = np.clip(rng.poisson(1.6, n), 0, 10)
    prior_campaigns = np.clip(rng.poisson(1.2, n), 0, 12)
    followers = np.exp(rng.normal(np.log(180), 1.0, n)).clip(5, 20000).round()
    launch_month = rng.integers(1, 13, n)
    share_channels = np.clip(rng.poisson(1.8, n), 0, 5)

    logit = (
        -2.75
        - 1.05 * (np.log(goal) - np.log(650))
        + 0.38 * np.log1p(followers) / np.log(10) * 1.0
        + 0.22 * np.minimum(photos, 6)
        - 0.05 * np.maximum(photos - 8, 0)
        + 0.55 * has_video
        + 0.45 * np.tanh((desc_words - 120) / 120)
        + 0.20 * updates
        + 0.16 * prior_campaigns
        + 0.012 * duration
        + 0.35 * (health == "Minor injury")
        + 0.55 * (health == "Recovering")
        + 0.30 * (health == "Chronic / special needs")
        - 0.45 * (age_months > 96)
        + 0.25 * (org_type == "Shelter")
        + 0.30 * (purpose == "Surgery")
        + 0.18 * share_channels
        + 0.20 * np.isin(launch_month, [12, 1, 2])
        - 0.30 * (species == "Cat") * 0.5
        + rng.normal(0, 0.35, n)  # unobserved campaign quality
    )
    p_true = _sigmoid(logit)
    reached = rng.random(n) < p_true
    # observed share of goal raised (right-censored at goal for successes)
    frac = np.where(reached, 1.0, np.clip(p_true * rng.uniform(0.55, 1.0, n), 0.0, 0.99))
    df = pd.DataFrame({
        "campaign_id": [f"C{i:05d}" for i in range(n)],
        "species": species,
        "age_months": age_months.astype(int),
        "health": health,
        "org_type": org_type,
        "purpose": purpose,
        "state": state,
        "goal_myr": goal.astype(int),
        "duration_days": duration,
        "photo_count": photos,
        "description_words": desc_words.astype(int),
        "has_video": has_video.astype(int),
        "updates_planned": updates,
        "org_prior_campaigns": prior_campaigns,
        "org_followers": followers.astype(int),
        "launch_month": launch_month,
        "share_channels": share_channels,
        "pct_of_goal_raised": frac.round(3),
        "reached_goal_30d": reached.astype(int),
    })
    return df, p_true


DONOR_FEATURES = [
    "days_since_last_visit", "visits_30d", "prior_donations", "avg_prior_gift_myr",
    "days_since_last_donation", "species_match", "health_urgency", "campaign_pct_funded",
    "days_left", "ask_amount_myr", "channel", "device", "hour_local", "returning_supporter",
]


def make_donor_sessions(n: int = 40000, seed: int = SEED + 1):
    """Donor visit sessions on campaign pages. Target: donated in this session."""
    rng = np.random.default_rng(seed)
    days_since_last_visit = np.clip(rng.exponential(12, n), 0, 365).round()
    visits_30d = np.clip(rng.poisson(2.2, n), 0, 30)
    prior_donations = np.clip(rng.poisson(0.9, n), 0, 25)
    avg_prior_gift = np.where(prior_donations > 0, np.exp(rng.normal(np.log(30), 0.6, n)), 0).round(1)
    days_since_last_donation = np.where(prior_donations > 0, np.clip(rng.exponential(60, n), 0, 720), 999).round()
    species_match = (rng.random(n) < 0.5).astype(int)
    health_urgency = rng.choice([0, 1, 2, 3], n, p=[0.45, 0.22, 0.20, 0.13])
    campaign_pct_funded = rng.beta(2.0, 2.2, n).round(3)
    days_left = rng.integers(0, 61, n)
    ask = rng.choice([5, 10, 20, 30, 50, 100], n, p=[0.15, 0.25, 0.25, 0.15, 0.13, 0.07])
    channel = rng.choice(CHANNELS, n, p=[0.30, 0.25, 0.18, 0.17, 0.10])
    device = rng.choice(DEVICES, n, p=[0.78, 0.22])
    hour = rng.integers(0, 24, n)
    returning = (prior_donations > 0).astype(int)
    # price sensitivity: newcomers balk at large asks; past donors tolerate asks near their usual gift
    ask_sensitivity = np.where(prior_donations > 0,
                               1.1 / (1.0 + avg_prior_gift / 25.0) + 0.25,
                               1.35) + rng.normal(0, 0.08, n)
    ask_sensitivity = np.clip(ask_sensitivity, 0.15, 2.5)

    # goal-gradient: people give more when a campaign is close to its goal
    goal_gradient = 0.9 * np.exp(-((campaign_pct_funded - 0.85) ** 2) / 0.03)
    logit = (
        -3.05
        + 0.55 * np.log1p(prior_donations)
        + 0.30 * returning
        - 0.004 * np.minimum(days_since_last_donation, 365) * (prior_donations > 0)
        + 0.10 * np.log1p(visits_30d)
        - 0.010 * np.minimum(days_since_last_visit, 120)
        + 0.35 * species_match
        + 0.22 * health_urgency
        + goal_gradient
        + 0.35 * (days_left <= 3)
        - ask_sensitivity * np.log(ask / 10.0)
        + 0.25 * (channel == "whatsapp")
        + 0.10 * (channel == "email")
        - 0.15 * (device == "desktop") * 0.3
        + 0.20 * ((hour >= 20) | (hour <= 1))
        + rng.normal(0, 0.3, n)
    )
    p_true = _sigmoid(logit)
    donated = (rng.random(n) < p_true).astype(int)
    amount = np.where(donated == 1, np.maximum(ask * rng.choice([1, 1, 1, 2, 0.5], n), 2), 0).round(2)
    df = pd.DataFrame({
        "session_id": [f"S{i:06d}" for i in range(n)],
        "days_since_last_visit": days_since_last_visit.astype(int),
        "visits_30d": visits_30d,
        "prior_donations": prior_donations,
        "avg_prior_gift_myr": avg_prior_gift,
        "days_since_last_donation": days_since_last_donation.astype(int),
        "species_match": species_match,
        "health_urgency": health_urgency,
        "campaign_pct_funded": campaign_pct_funded,
        "days_left": days_left,
        "ask_amount_myr": ask,
        "channel": channel,
        "device": device,
        "hour_local": hour,
        "returning_supporter": returning,
        "latent_ask_sensitivity_DO_NOT_USE_AS_FEATURE": ask_sensitivity.round(4),
        "donated": donated,
        "donation_amount_myr": amount,
    })
    return df, p_true


def make_engagement_events(n: int = 30000, seed: int = SEED + 2):
    """Community actions (daily check-ins, shares, quiz plays, care-log posts).
    Target: is_bot (automated / incentivised abuse). ~9% bots."""
    rng = np.random.default_rng(seed)
    is_bot = (rng.random(n) < 0.09).astype(int)
    h = is_bot.astype(bool)

    actions_per_hour = np.where(h, rng.gamma(4.0, 6.0, n), rng.gamma(1.6, 1.6, n))
    # humans have irregular timing; bots are metronomic (low CV) or bursty
    interval_cv = np.where(h, np.abs(rng.normal(0.18, 0.12, n)), np.abs(rng.normal(0.95, 0.35, n)))
    account_age_days = np.where(h, np.clip(rng.exponential(6, n), 0, 400), np.clip(rng.exponential(220, n), 0, 3000))
    session_seconds = np.where(h, np.clip(rng.gamma(1.2, 6, n), 1, 600), np.clip(rng.gamma(3.0, 45, n), 3, 3600))
    device_accounts = np.where(h, 1 + rng.poisson(4.0, n), 1 + rng.poisson(0.25, n))
    ip_accounts_24h = np.where(h, 1 + rng.poisson(7.0, n), 1 + rng.poisson(0.6, n))
    night_share = np.where(h, rng.beta(2.5, 2.5, n), rng.beta(1.3, 6.0, n))
    action_entropy = np.where(h, rng.beta(1.5, 4.0, n), rng.beta(3.5, 2.2, n))
    verified_contact = np.where(h, rng.random(n) < 0.25, rng.random(n) < 0.80).astype(int)
    share_click_ratio = np.where(h, rng.beta(1.2, 9, n), rng.beta(2.2, 4.0, n))
    # label noise: ~3% of labels flipped (moderators are imperfect)
    noisy = rng.random(n) < 0.03
    label = np.where(noisy, 1 - is_bot, is_bot)

    df = pd.DataFrame({
        "event_id": [f"E{i:06d}" for i in range(n)],
        "actions_per_hour": actions_per_hour.round(2),
        "interval_cv": interval_cv.round(3),
        "account_age_days": account_age_days.round(1),
        "session_seconds": session_seconds.round(0).astype(int),
        "device_accounts": device_accounts,
        "ip_accounts_24h": ip_accounts_24h,
        "night_share": night_share.round(3),
        "action_entropy": action_entropy.round(3),
        "verified_contact": verified_contact,
        "share_click_ratio": share_click_ratio.round(3),
        "is_bot": label,
    })
    return df, is_bot
