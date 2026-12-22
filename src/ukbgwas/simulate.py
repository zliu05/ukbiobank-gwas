"""Simulate a UK Biobank-like cohort: structured, partly related samples and a
quantitative trait with known causal variants.

Nothing here is UK Biobank data. The point is to reproduce the *features* of UKB that
shape a GWAS pipeline, so the same code can later run on the real thing:

  * population structure  - Balding-Nichols allele frequencies over several
    subpopulations, so principal components carry real signal and an uncorrected
    analysis is inflated;
  * cryptic relatedness   - a share of samples are full-sibling pairs, which a
    whole-genome mixed model has to absorb;
  * genotyping artefacts  - per-variant missingness, a few badly genotyped variants,
    a rare-variant tail below the usual MAF filter;
  * nuisance covariates   - age, sex, genotyping array batch, assessment centre,
    mirroring UKB fields 21022, 31, 22000 and 54;
  * a height-like trait    - UKB field 50, polygenic with heritability `h2` spread over
    `n_causal` variants, plus a sex effect, an array batch effect and a controlled amount
    of confounding by ancestry.

The ancestry confounding is set as a target: `ancestry_r2` is the share of trait variance
the first principal component explains once everything is combined. It has to be set that
way rather than as a fixed coefficient, because the causal variants' own frequencies
differ between subpopulations, so the polygenic score is already correlated with ancestry
by an amount that changes from seed to seed. Fixing the realised share is what makes the
inflation shown by the uncorrected analysis reproducible.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from .plinkio import BedWriter, write_bim, write_fam

CHROM_WEIGHTS = np.array(  # rough relative autosome lengths (GRCh37), for spreading variants
    [249, 243, 198, 191, 181, 171, 159, 146, 141, 136, 135, 134, 115, 107, 103, 90, 81, 78, 59, 63, 48, 51], float)


@dataclass
class SimConfig:
    n_samples: int = 5_000
    n_variants: int = 50_000
    n_causal: int = 50
    h2: float = 0.30                 # share of the genetic-plus-residual variance from causal
                                     # variants; the sex, age, array and ancestry terms add
                                     # more variance on top, so the realised share of total
                                     # trait variance is lower and is reported in the metadata
    n_populations: int = 3
    fst: float = 0.02                # divergence between subpopulations
    pop_weights: tuple = (0.70, 0.20, 0.10)
    frac_sib_pairs: float = 0.08     # share of samples that sit in a full-sibling pair
    missing_rate: float = 0.002      # baseline per-genotype missingness
    frac_bad_variants: float = 0.01  # variants given 5-20% missingness, to be caught by QC
    rare_fraction: float = 0.25      # share of variants with MAF below 1%
    n_pcs: int = 10
    pca_thin: int = 10               # every Nth common variant feeds the PCA
    trait_mean: float = 168.0        # cm, standing height (UKB field 50)
    trait_sd: float = 7.3      # within-sex SD; the sex effect widens the pooled SD to ~9 cm
    sex_effect: float = 13.0         # cm, male minus female
    array_effect: float = 0.15       # cm, batch artefact between the two genotyping arrays
    ancestry_r2: float = 0.02        # share of trait variance explained by the ancestry axis
    age_effect: float = -0.04        # cm per year (cohort effect / shrinkage with age)
    seed: int = 2026

    @property
    def n_sib_pairs(self) -> int:
        return int(self.n_samples * self.frac_sib_pairs / 2)


def _bn_frequencies(rng, p_anc: np.ndarray, fst: float, n_pop: int) -> np.ndarray:
    """Balding-Nichols: subpopulation frequencies around an ancestral frequency."""
    a = p_anc * (1 - fst) / fst
    b = (1 - p_anc) * (1 - fst) / fst
    return np.clip(rng.beta(a[:, None], b[:, None], size=(p_anc.size, n_pop)), 1e-4, 1 - 1e-4)


def _family_structure(cfg: SimConfig, rng):
    """Assign every sample to a subpopulation, and pair up some of them as siblings.

    Returns population index per sample and a (n_pairs, 2) array of sibling sample indices.
    """
    n, n_pairs = cfg.n_samples, cfg.n_sib_pairs
    w = np.asarray(cfg.pop_weights, float)[: cfg.n_populations]
    w = w / w.sum()
    pop = rng.choice(cfg.n_populations, size=n, p=w)
    idx = rng.permutation(n)[: 2 * n_pairs].reshape(n_pairs, 2)
    pop[idx[:, 1]] = pop[idx[:, 0]]  # siblings share a subpopulation
    return pop, idx


def _draw_dosages(rng, freq_by_pop: np.ndarray, pop: np.ndarray, sibs: np.ndarray) -> np.ndarray:
    """One variant's dosages: binomial draws, with sibling pairs drawn through two shared parents."""
    p = freq_by_pop[pop]
    d = rng.binomial(2, p).astype(np.int16)
    if sibs.size:
        pp = freq_by_pop[pop[sibs[:, 0]]]
        dad, mum = rng.binomial(2, pp), rng.binomial(2, pp)
        for k in range(2):  # each sibling inherits one allele from each parent
            d[sibs[:, k]] = rng.binomial(1, dad / 2) + rng.binomial(1, mum / 2)
    return d


def _group_r2(pcs: np.ndarray, pop: np.ndarray) -> float:
    """Share of the variance of the leading components explained by the true population labels."""
    total = ((pcs - pcs.mean(0)) ** 2).sum()
    within = sum(((pcs[pop == k] - pcs[pop == k].mean(0)) ** 2).sum() for k in np.unique(pop))
    return 0.0 if total <= 0 else float(1 - within / total)


def _ancestry_coefficient(base: np.ndarray, anc: np.ndarray, target_r2: float) -> float:
    """Coefficient on the ancestry axis that makes it explain `target_r2` of trait variance.

    With b the trait before the ancestry term and a the ancestry axis scaled to unit
    variance, adding c*a gives cor(b + c a, a)^2 = (s + c)^2 / (var(b) + c^2 + 2 c s),
    where s = cov(b, a). Writing u = s + c, the c^2 and cross terms cancel and
    u^2 (1 - t) = t (var(b) - s^2), which has one positive root.
    """
    if target_r2 <= 0:
        return 0.0
    if not 0 < target_r2 < 1:
        raise ValueError("ancestry_r2 must lie in [0, 1)")
    a = (anc - anc.mean()) / anc.std()
    b = base - base.mean()
    s = float(np.cov(b, a, bias=True)[0, 1])
    v = float(b.var())
    u = np.sqrt(target_r2 * max(v - s ** 2, 0.0) / (1 - target_r2))
    return float(u - s)


def simulate(cfg: SimConfig, outdir: str | Path) -> dict:
    """Write {cohort.bed,bim,fam}, phenotypes.tsv, covariates.tsv and truth.tsv under `outdir`."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    n, m = cfg.n_samples, cfg.n_variants

    pop, sibs = _family_structure(cfg, rng)

    # ---- variant annotation: spread over the autosomes, with a rare tail ----
    chrom = np.sort(1 + np.searchsorted(np.cumsum(CHROM_WEIGHTS / CHROM_WEIGHTS.sum()), rng.random(m)))
    # Each chromosome gets its own coordinate system, running from 1 to its length in bases.
    pos = np.concatenate([np.sort(rng.integers(1, int(CHROM_WEIGHTS[c - 1] * 1e6), (chrom == c).sum()))
                          for c in range(1, 23)])
    n_rare = int(m * cfg.rare_fraction)
    p_anc = np.concatenate([rng.uniform(0.001, 0.01, n_rare), rng.uniform(0.01, 0.5, m - n_rare)])
    p_anc = rng.permutation(p_anc)
    freq = _bn_frequencies(rng, p_anc, cfg.fst, cfg.n_populations)
    snp_id = [f"rs{1_000_000 + i}" for i in range(m)]
    alleles = np.array(["A", "C", "G", "T"])
    a1 = alleles[rng.integers(0, 4, m)]
    a2 = np.array([alleles[(np.where(alleles == x)[0][0] + 1 + rng.integers(0, 3)) % 4] for x in a1])

    miss = np.full(m, cfg.missing_rate)
    bad = rng.random(m) < cfg.frac_bad_variants
    miss[bad] = rng.uniform(0.05, 0.20, bad.sum())

    # ---- causal variants: common, and spread across chromosomes ----
    common = np.flatnonzero((p_anc > 0.05) & ~bad)
    causal = np.sort(rng.choice(common, cfg.n_causal, replace=False))
    beta = rng.normal(0, 1, cfg.n_causal)

    # ---- stream genotypes to .bed, keeping the causal dosages and a thinned PCA set ----
    g_causal = np.zeros((cfg.n_causal, n), dtype=np.float32)
    pca_cols, pca_keep = [], np.flatnonzero(p_anc > 0.05)[:: cfg.pca_thin]
    pca_keep_set = set(pca_keep.tolist())
    causal_pos = {v: k for k, v in enumerate(causal)}
    obs_maf, obs_miss = np.zeros(m), np.zeros(m)

    with BedWriter(out / "cohort.bed", n) as w:
        for j in range(m):
            d = _draw_dosages(rng, freq[j], pop, sibs)
            if j in causal_pos:
                g_causal[causal_pos[j]] = d
            if j in pca_keep_set:
                pca_cols.append(d.astype(np.float32))
            dm = np.where(rng.random(n) < miss[j], -1, d)
            seen = dm >= 0
            obs_miss[j] = 1 - seen.mean()
            f = dm[seen].mean() / 2 if seen.any() else 0.0
            obs_maf[j] = min(f, 1 - f)
            w.write(dm)

    # ---- principal components from the thinned common variants ----
    X = np.asarray(pca_cols).T                       # samples x variants
    p_hat = X.mean(0) / 2
    X = (X - 2 * p_hat) / np.sqrt(2 * p_hat * (1 - p_hat) + 1e-12)
    Xs = X / np.sqrt(X.shape[1])
    total_ss = float((Xs ** 2).sum())        # all of the variance, not just the kept components
    # ARPACK starts from a random vector unless given one, which would make the components,
    # and so the trait built on them, differ slightly between runs of the same seed.
    v0 = np.random.default_rng(cfg.seed + 1).normal(size=min(Xs.shape))
    U, S, _ = svds(Xs, k=cfg.n_pcs, v0=v0)
    pcs = (U * S)[:, ::-1]                           # svds returns ascending singular values
    pcs = pcs / pcs.std(0)
    # The sign of a principal component is arbitrary; fix it so repeated runs agree.
    flip = np.sign(pcs[np.abs(pcs).argmax(axis=0), np.arange(pcs.shape[1])])
    pcs = pcs * np.where(flip == 0, 1.0, flip)

    # ---- covariates, mirroring the UKB fields named in config/ukb_rap.yaml.template ----
    sex = rng.integers(0, 2, n)                      # 1 = male, matching UKB field 31 coding
    age = np.clip(rng.normal(56.5, 8.1, n), 39, 73).round(0)
    array = (rng.random(n) < 0.05).astype(int)       # UKB Affy arrays: a small BiLEVE subset
    centre = rng.integers(0, 22, n)

    # ---- phenotype: polygenic + covariates + noise, scaled to the requested h2 ----
    gstd = (g_causal - g_causal.mean(1, keepdims=True)) / (g_causal.std(1, keepdims=True) + 1e-12)
    gv = beta @ gstd
    gv = gv / gv.std()
    resid_sd = cfg.trait_sd * np.sqrt(1 - cfg.h2)
    genetic = cfg.trait_sd * np.sqrt(cfg.h2) * gv
    nuisance = (cfg.sex_effect * (sex - 0.5)
                + cfg.age_effect * (age - age.mean())
                + cfg.array_effect * array)
    noise = rng.normal(0, resid_sd, n)
    anc = pcs[:, 0]

    base = genetic + nuisance + noise
    pheno = cfg.trait_mean + base + _ancestry_coefficient(base, anc, cfg.ancestry_r2) * anc

    base_null = nuisance + rng.normal(0, cfg.trait_sd, n)

    fid = [f"ID{i:07d}" for i in range(n)]
    write_fam(out / "cohort.fam", fid, fid, np.where(sex == 1, 1, 2))
    write_bim(out / "cohort.bim", chrom, snp_id, pos, a1, a2)

    # A second trait built the same way but with no causal variants. Structure, relatedness
    # and the nuisance covariates are all still there, so a correctly specified model must
    # return uniform p-values on it. That is the calibration check the pipeline reports.
    pheno_null = (cfg.trait_mean + base_null
                  + _ancestry_coefficient(base_null, anc, cfg.ancestry_r2) * anc)

    pd.DataFrame({"FID": fid, "IID": fid, "height": np.round(pheno, 2),
                  "height_null": np.round(pheno_null, 2)}).to_csv(
        out / "phenotypes.tsv", sep="\t", index=False)
    cov = pd.DataFrame({"FID": fid, "IID": fid, "age": age.astype(int), "sex": sex,
                        "array": array, "centre": centre})
    for k in range(cfg.n_pcs):
        cov[f"PC{k + 1}"] = np.round(pcs[:, k], 5)
    cov.to_csv(out / "covariates.tsv", sep="\t", index=False)

    pd.DataFrame({"SNP": [snp_id[i] for i in causal], "CHR": chrom[causal], "BP": pos[causal],
                  "A1": a1[causal], "true_beta_sd_units": np.round(
                      beta / np.linalg.norm(beta) * cfg.trait_sd * np.sqrt(cfg.h2), 6),
                  "sim_maf": np.round(obs_maf[causal], 5)}).to_csv(
        out / "truth.tsv", sep="\t", index=False)

    meta = {"config": asdict(cfg), "n_sib_pairs": cfg.n_sib_pairs,
            "n_bad_variants": int(bad.sum()),
            "n_rare_variants": int((obs_maf < 0.01).sum()),
            "observed_trait_sd": float(pheno.std()),
            "observed_null_trait_sd": float(pheno_null.std()),
            # realised, rather than requested: the share of trait variance the causal
            # variants and the ancestry axis actually account for in this draw
            "realised_h2_causal": float(np.corrcoef(genetic, pheno)[0, 1] ** 2),
            "realised_pc1_r2_trait": float(np.corrcoef(anc, pheno)[0, 1] ** 2),
            "realised_pc1_r2_null_trait": float(np.corrcoef(anc, pheno_null)[0, 1] ** 2),
            "pc1_var_explained": float((S[::-1][0] ** 2) / total_ss),
            "pc_population_r2": float(_group_r2(pcs[:, :2], pop))}
    (out / "simulation_meta.json").write_text(json.dumps(meta, indent=2))

    # The true subpopulation label. Real data has no such column; it is written so the demo
    # can show what the principal components recovered.
    pd.DataFrame({"FID": fid, "IID": fid, "population": pop}).to_csv(
        out / "truth_populations.tsv", sep="\t", index=False)

    pd.DataFrame({"SNP": snp_id, "CHR": chrom, "BP": pos, "MAF": np.round(obs_maf, 6),
                  "F_MISS": np.round(obs_miss, 6)}).to_csv(out / "variant_stats.tsv", sep="\t", index=False)
    return meta
