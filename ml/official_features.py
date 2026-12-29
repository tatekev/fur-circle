#!/usr/bin/env python3
"""
Build pet-level feature tables from the OFFICIAL Kaggle starter data for
PetFinder.my "AI Fur Good" (ml/data/official/), downloaded Dec 27, 2026.

Sources (both are real PetFinder.my data released by PetFinder.my on Kaggle):
  * petfinder-adoption-prediction/  - 14,993 labeled pet profiles (AdoptionSpeed 0-4),
    Google Vision image metadata JSON per photo, Google NLP sentiment JSON per description.
  * petfinder-pawpularity-score/    - 9,912 pet photos with 12 binary composition flags
    and a Pawpularity score derived from profile page views.

Outputs (cached, small):
  ml/data/official_adoption_features.csv
  ml/data/official_pawpularity_features.csv

Only information available when a listing is published is used as a feature.
AdoptionSpeed (the outcome) is kept only as the target.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OFF = ROOT / "ml" / "data" / "official"
AD = OFF / "petfinder-adoption-prediction"
PW = OFF / "petfinder-pawpularity-score"
OUT_AD = ROOT / "ml" / "data" / "official_adoption_features.csv"
OUT_PW = ROOT / "ml" / "data" / "official_pawpularity_features.csv"


def _sentiment(split: str) -> pd.DataFrame:
    rows = []
    for p in (AD / f"{split}_sentiment").glob("*.json"):
        d = json.loads(p.read_text())
        ds = d.get("documentSentiment") or {}
        rows.append({"PetID": p.stem,
                     "sent_score": ds.get("score", np.nan),
                     "sent_magnitude": ds.get("magnitude", np.nan),
                     "sent_sentences": len(d.get("sentences") or [])})
    return pd.DataFrame(rows)


def _image_meta(split: str) -> pd.DataFrame:
    agg = defaultdict(lambda: {"n": 0, "top": [], "second": [], "nlab": [], "crop": [], "pix": []})
    for p in (AD / f"{split}_metadata").glob("*.json"):
        pet = p.stem.split("-")[0]
        d = json.loads(p.read_text())
        a = agg[pet]
        a["n"] += 1
        labs = d.get("labelAnnotations") or []
        a["nlab"].append(len(labs))
        if labs:
            a["top"].append(labs[0].get("score", np.nan))
        if len(labs) > 1:
            a["second"].append(labs[1].get("score", np.nan))
        crops = (d.get("cropHintsAnnotation") or {}).get("cropHints") or []
        if crops:
            a["crop"].append(crops[0].get("confidence", np.nan))
        cols = ((d.get("imagePropertiesAnnotation") or {}).get("dominantColors") or {}).get("colors") or []
        if cols:
            c = cols[0].get("color", {})
            a["pix"].append(0.299 * c.get("red", 0) + 0.587 * c.get("green", 0) + 0.114 * c.get("blue", 0))
    rows = []
    for pet, a in agg.items():
        m = lambda xs: float(np.nanmean(xs)) if len(xs) else np.nan
        rows.append({"PetID": pet, "meta_photos": a["n"],
                     "meta_top_label_score": m(a["top"]),
                     "meta_second_label_score": m(a["second"]),
                     "meta_label_count": m(a["nlab"]),
                     "meta_crop_conf": m(a["crop"]),
                     "meta_brightness": m(a["pix"])})
    return pd.DataFrame(rows)


def build_adoption(write: bool = True) -> pd.DataFrame:
    if OUT_AD.exists():
        return pd.read_csv(OUT_AD)
    df = pd.read_csv(AD / "train" / "train.csv")
    sent = _sentiment("train")
    meta = _image_meta("train")
    df = df.merge(sent, on="PetID", how="left").merge(meta, on="PetID", how="left")
    desc = df["Description"].fillna("")
    df["desc_words"] = desc.str.split().str.len().astype(float)
    df["desc_chars"] = desc.str.len().astype(float)
    df["has_name"] = df["Name"].notna().astype(int)
    df["has_sentiment"] = df["sent_score"].notna().astype(int)
    df["has_video"] = (df["VideoAmt"] > 0).astype(int)
    df["has_second_breed"] = (df["Breed2"] > 0).astype(int)
    df["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    df["fee_free"] = (df["Fee"] == 0).astype(int)
    df["log_age"] = np.log1p(df["Age"].astype(float))
    df["meta_photos"] = df["meta_photos"].fillna(0)
    # Targets
    df["slow_adoption"] = (df["AdoptionSpeed"] >= 3).astype(int)   # 31-90 days or not adopted after 100 days
    df["not_adopted_100d"] = (df["AdoptionSpeed"] == 4).astype(int)
    breeds = pd.read_csv(AD / "BreedLabels.csv")
    states = pd.read_csv(AD / "StateLabels.csv")
    df["breed1_name"] = df["Breed1"].map(dict(zip(breeds.BreedID, breeds.BreedName))).fillna("Unknown")
    df["state_name"] = df["State"].map(dict(zip(states.StateID, states.StateName))).fillna("Unknown")
    df["species"] = df["Type"].map({1: "Dog", 2: "Cat"})
    if write:
        df.to_csv(OUT_AD, index=False)
    return df


def build_pawpularity(write: bool = True) -> pd.DataFrame:
    df = pd.read_csv(PW / "train.csv")
    if write:
        df.to_csv(OUT_PW, index=False)
    return df


if __name__ == "__main__":
    a = build_adoption()
    p = build_pawpularity()
    print("adoption features", a.shape, "slow rate", round(a.slow_adoption.mean(), 4),
          "not adopted rate", round(a.not_adopted_100d.mean(), 4))
    print("missing sentiment", int(a.sent_score.isna().sum()), "no image metadata", int((a.meta_photos == 0).sum()))
    print("rescuers", a.RescuerID.nunique())
    print("pawpularity", p.shape)
