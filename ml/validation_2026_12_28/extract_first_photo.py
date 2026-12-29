#!/usr/bin/env python3
"""Extract FIRST-photo (photo index 1) Google Vision metadata features for each pet.
Writes ml/validation_2026_12_28/first_photo_meta.csv (new file)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
META = HERE.parent / "data" / "official" / "petfinder-adoption-prediction" / "train_metadata"
rows = []
for p in META.glob("*-1.json"):
    pet = p.stem.rsplit("-", 1)[0]
    d = json.loads(p.read_text())
    labs = d.get("labelAnnotations") or []
    descs = [str(l.get("description", "")).lower() for l in labs]
    cols = ((d.get("imagePropertiesAnnotation") or {}).get("dominantColors") or {}).get("colors") or []
    crops = (d.get("cropHintsAnnotation") or {}).get("cropHints") or []
    r = {"PetID": pet, "fp_has_meta": 1,
         "fp_label_count": len(labs),
         "fp_top_label_score": labs[0].get("score", np.nan) if labs else np.nan,
         "fp_second_label_score": labs[1].get("score", np.nan) if len(labs) > 1 else np.nan,
         "fp_mean_label_score": float(np.mean([l.get("score", np.nan) for l in labs])) if labs else np.nan,
         "fp_top_label": descs[0] if descs else "none",
         "fp_has_kitten_puppy_label": int(any(k in x for x in descs for k in ("kitten", "puppy"))),
         "fp_has_human_label": int(any(k in x for x in descs for k in ("person", "human", "hand", "finger"))),
         "fp_has_cage_label": int(any(k in x for x in descs for k in ("cage", "crate", "kennel"))),
         "fp_crop_conf": crops[0].get("confidence", np.nan) if crops else np.nan,
         "fp_n_colors": len(cols)}
    if cols:
        c0 = cols[0]
        col = c0.get("color", {})
        rr, gg, bb = col.get("red", 0), col.get("green", 0), col.get("blue", 0)
        r["fp_brightness"] = 0.299 * rr + 0.587 * gg + 0.114 * bb
        r["fp_saturation"] = max(rr, gg, bb) - min(rr, gg, bb)
        r["fp_dom_color_pixel_fraction"] = c0.get("pixelFraction", np.nan)
        r["fp_dom_color_score"] = c0.get("score", np.nan)
        r["fp_top3_color_pixel_fraction"] = float(sum(c.get("pixelFraction", 0) for c in cols[:3]))
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(HERE / "first_photo_meta.csv", index=False)
print(df.shape)
print(df.fp_top_label.value_counts().head(15))
