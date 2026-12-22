"""Sample and variant quality control, with the same thresholds a UKB analysis would use.

Each filter here has a plain plink2 equivalent, named in the docstrings and in
`scripts/rap/02_qc.sh`, so the thresholds used on the demo data are the thresholds used
on the real data.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .plinkio import read_blocks


@dataclass
class QCConfig:
    maf: float = 0.01            # plink2 --maf
    geno: float = 0.02           # plink2 --geno  (per-variant missingness)
    hwe: float = 1e-15           # plink2 --hwe   (UKB array QC uses a very loose threshold)
    mind: float = 0.02           # plink2 --mind  (per-sample missingness)
    step1_maf: float = 0.01      # regenie step 1 wants common, well-genotyped variants
    step1_geno: float = 0.01
    step1_max_variants: int = 20_000
    seed: int = 7


def variant_stats(prefix: str | Path, block: int = 2000) -> pd.DataFrame:
    """Per-variant allele frequency, missingness, genotype counts and an HWE chi-square p-value."""
    bim = pd.read_csv(f"{prefix}.bim", sep="\t", header=None,
                      names=["CHR", "SNP", "CM", "BP", "A1", "A2"])
    rows = []
    for _, G in read_blocks(prefix, block):
        seen = ~np.isnan(G)
        n = seen.sum(1)
        n_hom_a1 = np.nansum(G == 2, axis=1)
        n_het = np.nansum(G == 1, axis=1)
        n_hom_a2 = np.nansum(G == 0, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(n > 0, (2 * n_hom_a1 + n_het) / (2 * np.maximum(n, 1)), 0.0)
        rows.append(np.column_stack([f, 1 - n / G.shape[1], n_hom_a1, n_het, n_hom_a2]))
    s = np.vstack(rows)
    out = bim[["CHR", "SNP", "BP", "A1", "A2"]].copy()
    out["A1_FREQ"], out["F_MISS"] = s[:, 0], s[:, 1]
    out["MAF"] = np.minimum(out.A1_FREQ, 1 - out.A1_FREQ)
    out["N_HOM_A1"], out["N_HET"], out["N_HOM_A2"] = s[:, 2].astype(int), s[:, 3].astype(int), s[:, 4].astype(int)
    out["HWE_P"] = hwe_chisq_p(out.N_HOM_A1.to_numpy(), out.N_HET.to_numpy(), out.N_HOM_A2.to_numpy())
    return out


def hwe_chisq_p(n_hom_a1: np.ndarray, n_het: np.ndarray, n_hom_a2: np.ndarray) -> np.ndarray:
    """One-degree-of-freedom chi-square test of Hardy-Weinberg proportions.

    plink2 --hwe uses an exact midp test by default; at the loose thresholds used for array
    QC the two agree on which variants are dropped, and the chi-square needs no large
    factorials. Variants with no observed genotypes get p = 1 (they are removed by --geno).
    """
    n = n_hom_a1 + n_het + n_hom_a2
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(n > 0, (2 * n_hom_a1 + n_het) / (2 * np.maximum(n, 1)), 0.5)
        exp = np.column_stack([n * p ** 2, 2 * n * p * (1 - p), n * (1 - p) ** 2])
        obs = np.column_stack([n_hom_a1, n_het, n_hom_a2])
        chi2 = np.where(exp > 0, (obs - exp) ** 2 / np.maximum(exp, 1e-12), 0.0).sum(1)
    return np.where(n > 0, stats.chi2.sf(chi2, 1), 1.0)


def sample_missingness(prefix: str | Path, block: int = 2000) -> pd.DataFrame:
    """Per-sample missingness, the input to plink2 --mind."""
    fam = pd.read_csv(f"{prefix}.fam", sep=r"\s+", header=None,
                      names=["FID", "IID", "PAT", "MAT", "SEX", "PHENO"])
    missing = np.zeros(len(fam))
    total = 0
    for _, G in read_blocks(prefix, block):
        missing += np.isnan(G).sum(0)
        total += G.shape[0]
    fam = fam[["FID", "IID"]].copy()
    fam["F_MISS"] = missing / total
    return fam


def run_qc(prefix: str | Path, outdir: str | Path, cfg: QCConfig = QCConfig()) -> dict:
    """Write variant_qc.tsv, sample_qc.tsv, qc_pass.snplist, step1.snplist and qc_summary.json."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    v = variant_stats(prefix)
    s = sample_missingness(prefix)

    v["pass_maf"] = v.MAF >= cfg.maf
    v["pass_geno"] = v.F_MISS <= cfg.geno
    v["pass_hwe"] = v.HWE_P >= cfg.hwe
    v["PASS"] = v.pass_maf & v.pass_geno & v.pass_hwe
    s["PASS"] = s.F_MISS <= cfg.mind

    keep = v.loc[v.PASS, "SNP"]
    keep.to_csv(out / "qc_pass.snplist", index=False, header=False)

    # regenie step 1 reads a thinned set of common, well-genotyped variants. On real data this
    # set is LD-pruned (plink2 --indep-pairwise 1000 100 0.9); the simulated variants are in
    # linkage equilibrium, so thinning here is a random subsample and no LD is removed.
    cand = v[(v.MAF >= cfg.step1_maf) & (v.F_MISS <= cfg.step1_geno) & v.pass_hwe]
    if len(cand) > cfg.step1_max_variants:
        cand = cand.sample(cfg.step1_max_variants, random_state=cfg.seed).sort_index()
    cand["SNP"].to_csv(out / "step1.snplist", index=False, header=False)

    v.to_csv(out / "variant_qc.tsv", sep="\t", index=False)
    s.to_csv(out / "sample_qc.tsv", sep="\t", index=False)
    summary = {"thresholds": asdict(cfg), "n_variants": len(v), "n_samples": len(s),
               "variants_failing_maf": int((~v.pass_maf).sum()),
               "variants_failing_geno": int((~v.pass_geno).sum()),
               "variants_failing_hwe": int((~v.pass_hwe).sum()),
               "variants_pass": int(v.PASS.sum()),
               "samples_failing_mind": int((~s.PASS).sum()),
               "step1_variants": int(len(cand))}
    (out / "qc_summary.json").write_text(__import__("json").dumps(summary, indent=2))
    return summary
