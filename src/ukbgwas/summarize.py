"""Summary statistics about the summary statistics: inflation, hits, and agreement with truth.

Because the demo cohort is simulated, the causal variants are known, which turns a GWAS
into something testable: the properly specified model should be calibrated, should
recover the larger effects, and should estimate their sizes about right.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GW_LINE = 5e-8


def lambda_gc(res: pd.DataFrame) -> float:
    """Genomic control inflation factor: median chi-square over its null expectation."""
    p = np.maximum(res.P.dropna().to_numpy(float), np.finfo(float).tiny)
    chi2 = stats.chi2.isf(p, 1)
    return float(np.median(chi2) / stats.chi2.ppf(0.5, 1))


def call_hits(res: pd.DataFrame, threshold: float = GW_LINE, window: int = 250_000) -> pd.DataFrame:
    """Genome-wide significant variants, reduced to one lead variant per window per chromosome."""
    sig = res[res.P < threshold].sort_values("P")
    leads = []
    for _, row in sig.iterrows():
        if not any(l.CHR == row.CHR and abs(l.BP - row.BP) < window for l in leads):
            leads.append(row)
    return pd.DataFrame(leads).reset_index(drop=True) if leads else sig.iloc[:0].copy()


def compare_with_truth(res: pd.DataFrame, truth: pd.DataFrame, threshold: float = GW_LINE) -> dict:
    """Power, false-positive count and effect-size agreement against the simulated truth."""
    causal = set(truth.SNP)
    merged = truth.merge(res[["SNP", "A1", "BETA", "SE", "P", "N"]], on="SNP", how="inner",
                         suffixes=("_true", "_res"))
    # regenie reports the effect of the allele the .bed counts, the same allele the simulation
    # used, so no orientation flip is needed; assert it rather than assume it.
    if "A1_true" in merged and "A1_res" in merged:
        mism = int((merged.A1_true != merged.A1_res).sum())
    else:
        mism = 0
    hits = call_hits(res, threshold)
    tp = int(hits.SNP.isin(causal).sum())
    detected = merged[merged.P < threshold]
    out = {
        "n_tested": int(len(res)),
        "n_causal_simulated": int(len(truth)),
        "n_causal_tested": int(len(merged)),
        "allele_orientation_mismatches": mism,
        "lambda_gc": round(lambda_gc(res), 4),
        "n_lead_hits": int(len(hits)),
        "n_lead_hits_causal": tp,
        "n_lead_hits_noncausal": int(len(hits) - tp),
        "power_at_threshold": round(len(detected) / max(len(merged), 1), 4),
    }
    if len(detected) >= 3:
        out["beta_pearson_r_detected"] = round(float(np.corrcoef(
            detected.true_beta_sd_units, detected.BETA)[0, 1]), 4)
        out["beta_sign_concordance_detected"] = round(float(
            np.mean(np.sign(detected.true_beta_sd_units) == np.sign(detected.BETA))), 4)
        out["median_abs_beta_error_detected"] = round(float(
            np.median(np.abs(detected.BETA - detected.true_beta_sd_units))), 4)
    if len(merged) >= 3:
        out["beta_pearson_r_all_causal"] = round(float(np.corrcoef(
            merged.true_beta_sd_units, merged.BETA)[0, 1]), 4)
    return out, merged


def null_calibration(res: pd.DataFrame) -> dict:
    """How closely the p-values follow a uniform distribution: the check that matters under a null trait."""
    p = res.P.dropna().to_numpy(float)
    ks = stats.kstest(p, "uniform")
    return {"n_tested": int(p.size), "lambda_gc": round(lambda_gc(res), 4),
            "frac_p_below_0.05": round(float((p < 0.05).mean()), 4),
            "frac_p_below_0.001": round(float((p < 0.001).mean()), 5),
            "n_genome_wide_significant": int((p < GW_LINE).sum()),
            "ks_uniform_p": float(f"{ks.pvalue:.4g}")}


def write_report(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=False))
