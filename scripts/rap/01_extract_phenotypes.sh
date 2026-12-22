#!/usr/bin/env bash
# UNTESTED TEMPLATE - read scripts/rap/README.md first.
# Pull the trait and covariates out of the RAP dataset into a regenie-ready table.
set -euo pipefail

PROJECT="${PROJECT:?set PROJECT to your RAP project id}"
DATASET="${DATASET:?set DATASET to e.g. app12345_20250101.dataset}"
OUT="${OUT:-/pheno}"

# Field names on RAP follow p<field>_i<instance>_a<array>, e.g. p50_i0 for standing height
# at the first assessment and p22009_a1..a10 for the first ten genetic principal components.
FIELDS="participant.eid,participant.p50_i0,participant.p31,participant.p21022,\
participant.p22000,participant.p54_i0,participant.p22006,participant.p22019,participant.p22027,participant.p22021"
for i in $(seq 1 10); do FIELDS="${FIELDS},participant.p22009_a${i}"; done

dx extract_dataset "${PROJECT}:${DATASET}" --fields "${FIELDS}" --delimiter $'\t' -o phenotypes_raw.tsv

# Shape it into the two files regenie wants, and apply the standard exclusions.
python3 - <<'PY'
import pandas as pd, numpy as np
d = pd.read_csv("phenotypes_raw.tsv", sep="\t")
d.columns = [c.replace("participant.", "") for c in d.columns]
withdrawn = set(pd.read_csv("withdrawals.csv", header=None)[0]) if __import__("os").path.exists("withdrawals.csv") else set()

keep = (~d.eid.isin(withdrawn)) & d.p50_i0.notna() & d.p22019.isna() & d.p22027.isna()
d = d[keep].copy()
d["FID"] = d["IID"] = d.eid
d["array"] = (d.p22000 < 0).astype(int)     # negative batch codes are the UKBiLEVE array
pcs = {f"PC{i}": d[f"p22009_a{i}"] for i in range(1, 11)}

d.assign(height=d.p50_i0)[["FID", "IID", "height"]].to_csv("phenotypes.tsv", sep="\t", index=False)
pd.DataFrame({"FID": d.FID, "IID": d.IID, "age": d.p21022, "sex": d.p31,
              "array": d.array, "centre": d.p54_i0, **pcs}).to_csv("covariates.tsv", sep="\t", index=False)
print(len(d), "participants retained")
PY

dx upload phenotypes.tsv covariates.tsv --path "${PROJECT}:${OUT}/" --brief
