#!/usr/bin/env python3
"""Audit the official Kaggle starter data for petfinder-ai-fur-good. Writes ml/data/official/AUDIT.md."""
import json, glob, os, hashlib
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OFF = ROOT / "ml" / "data" / "official"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 50)

def dup_check(a, b):
    return hashlib.md5(open(a, "rb").read()).hexdigest() == hashlib.md5(open(b, "rb").read()).hexdigest()

for f in ["petfinder-adoption-prediction/train/train.csv", "petfinder-adoption-prediction/test/test.csv",
          "petfinder-pawpularity-score/train.csv", "petfinder-pawpularity-score/test.csv",
          "petfinder-pawpularity-score/sample_submission.csv", "petfinder-adoption-prediction/test/sample_submission.csv"]:
    df = pd.read_csv(OFF / f)
    print("\n#####", f, df.shape, "bytes", (OFF / f).stat().st_size)
    print("cols:", df.columns.tolist())
    print("missing:", {k: int(v) for k, v in df.isna().sum().items() if v})
    print(df.head(2).drop(columns=[c for c in df.columns if c == "Description"]).T.to_string())

tr = pd.read_csv(OFF / "petfinder-adoption-prediction/train/train.csv")
print("\nAdoptionSpeed distribution:"); print(tr.AdoptionSpeed.value_counts().sort_index())
print("Type:", tr.Type.value_counts().to_dict(), "RescuerID unique:", tr.RescuerID.nunique(), "PetID unique:", tr.PetID.nunique())
print("PhotoAmt describe:", tr.PhotoAmt.describe().to_dict())
print("dup RescuerID max listings:", tr.RescuerID.value_counts().max())

for f in sorted(glob.glob(str(OFF / "petfinder-adoption-prediction/*.csv"))):
    df = pd.read_csv(f); print("\n##", os.path.relpath(f, OFF), df.shape, df.columns.tolist())

for d in ["petfinder-adoption-prediction/train_metadata", "petfinder-adoption-prediction/train_sentiment",
          "petfinder-adoption-prediction/test_metadata", "petfinder-adoption-prediction/test_sentiment"]:
    fs = sorted(glob.glob(str(OFF / d / "*")))
    print("\n##", d, len(fs), [os.path.basename(x) for x in fs[:3]])
    print(json.dumps(json.load(open(fs[0])))[:1500])

for d in ["petfinder-adoption-prediction/train_images", "petfinder-adoption-prediction/test_images",
          "petfinder-pawpularity-score/train", "petfinder-pawpularity-score/test"]:
    fs = glob.glob(str(OFF / d / "*"))
    print("\n##", d, len(fs), "files", round(sum(os.path.getsize(x) for x in fs) / 1e6, 1), "MB")

pw = pd.read_csv(OFF / "petfinder-pawpularity-score/train.csv")
print("\nPawpularity describe:", pw.Pawpularity.describe().to_dict())
A = OFF / "petfinder-adoption-prediction"
for a, b in [("BreedLabels.csv", "breed_labels.csv"), ("BreedLabels.csv", "PetFinder-BreedLabels.csv"),
             ("StateLabels.csv", "state_labels.csv"), ("StateLabels.csv", "PetFinder-StateLabels.csv"),
             ("ColorLabels.csv", "color_labels.csv"), ("ColorLabels.csv", "PetFinder-ColorLabels.csv")]:
    print("identical", a, b, dup_check(A / a, A / b))
