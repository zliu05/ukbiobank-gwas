"""The simulated cohort must actually contain the features the pipeline is built to handle."""
import numpy as np
import pandas as pd
import pytest
from bed_reader import open_bed

from ukbgwas.simulate import SimConfig, simulate


def test_files_and_shapes(tiny):
    d, cfg = tiny["dir"], tiny["cfg"]
    for f in ("cohort.bed", "cohort.bim", "cohort.fam", "phenotypes.tsv",
              "covariates.tsv", "truth.tsv", "variant_stats.tsv", "simulation_meta.json"):
        assert (d / f).exists(), f
    bim = pd.read_csv(d / "cohort.bim", sep="\t", header=None)
    fam = pd.read_csv(d / "cohort.fam", sep=r"\s+", header=None)
    assert len(bim) == cfg.n_variants and len(fam) == cfg.n_samples
    assert open_bed(str(d / "cohort.bed")).read().shape == (cfg.n_samples, cfg.n_variants)
    assert bim[0].is_monotonic_increasing                      # sorted by chromosome
    for _, g in bim.groupby(0):
        assert g[3].is_monotonic_increasing                    # and by position within one


def test_truth_is_consistent_with_the_genotypes(tiny):
    d = tiny["dir"]
    truth = pd.read_csv(d / "truth.tsv", sep="\t")
    bim = pd.read_csv(d / "cohort.bim", sep="\t", header=None,
                      names=["CHR", "SNP", "CM", "BP", "A1", "A2"])
    merged = truth.merge(bim, on="SNP", suffixes=("", "_bim"))
    assert len(merged) == len(truth)
    assert (merged.A1 == merged.A1_bim).all()                  # effect allele is the counted allele
    assert (merged.CHR == merged.CHR_bim).all() and (merged.BP == merged.BP_bim).all()
    assert (truth.sim_maf > 0.05).all()                        # causal variants are common


def test_causal_variants_actually_associate(tiny):
    """A simple correlation between causal dosage and the trait must be stronger than for random variants."""
    d = tiny["dir"]
    truth = pd.read_csv(d / "truth.tsv", sep="\t")
    bim = pd.read_csv(d / "cohort.bim", sep="\t", header=None, names=list("abcdef"))
    pheno = pd.read_csv(d / "phenotypes.tsv", sep="\t")
    G = open_bed(str(d / "cohort.bed")).read(dtype="float32")
    idx = bim.index[bim.b.isin(truth.SNP)].to_numpy()
    y = pheno.height.to_numpy()

    def abs_r(cols):
        out = []
        for j in cols:
            g = G[:, j]
            g = np.where(np.isnan(g), np.nanmean(g), g)
            if g.std() > 0:
                out.append(abs(np.corrcoef(g, y)[0, 1]))
        return np.mean(out)

    rng = np.random.default_rng(1)
    others = rng.choice(np.setdiff1d(np.arange(G.shape[1]), idx), 300, replace=False)
    assert abs_r(idx) > 3 * abs_r(others)


def test_null_trait_has_no_genetic_signal(tiny):
    """height_null keeps the covariate and ancestry effects but drops the causal effects.

    It cannot be tested by asking for weaker correlations outright: the causal variants
    differ in frequency between subpopulations, so they correlate with the ancestry axis
    and therefore with any ancestry-confounded trait. The test is that on the null trait
    the causal variants behave like any other variant, while on the real trait they do not.
    """
    d = tiny["dir"]
    truth = pd.read_csv(d / "truth.tsv", sep="\t")
    bim = pd.read_csv(d / "cohort.bim", sep="\t", header=None, names=list("abcdef"))
    ph = pd.read_csv(d / "phenotypes.tsv", sep="\t")
    cov = pd.read_csv(d / "covariates.tsv", sep="\t")
    G = open_bed(str(d / "cohort.bed")).read(dtype="float32")
    idx = bim.index[bim.b.isin(truth.SNP)].to_numpy()
    rng = np.random.default_rng(1)
    others = rng.choice(np.setdiff1d(np.arange(G.shape[1]), idx), 400, replace=False)

    def mean_abs_r(cols, y):
        out = []
        for j in cols:
            g = np.where(np.isnan(G[:, j]), np.nanmean(G[:, j]), G[:, j])
            if g.std() > 0:
                out.append(abs(np.corrcoef(g, y)[0, 1]))
        return float(np.mean(out))

    real_ratio = mean_abs_r(idx, ph.height) / mean_abs_r(others, ph.height)
    null_ratio = mean_abs_r(idx, ph.height_null) / mean_abs_r(others, ph.height_null)
    assert real_ratio > 2.5          # causal variants stand out on the real trait
    assert null_ratio < 1.6          # and do not on the null trait
    # the confounding itself survives, which is what makes the null trait a useful check
    assert abs(np.corrcoef(cov.PC1, ph.height_null)[0, 1]) > 0.05


def test_sibling_pairs_create_relatedness(tiny):
    """Sibling pairs should share about half their genome; unrelated pairs should not."""
    d, cfg = tiny["dir"], tiny["cfg"]
    G = open_bed(str(d / "cohort.bed")).read(dtype="float32")
    G = np.where(np.isnan(G), np.nanmean(G, axis=0), G)
    p = G.mean(0) / 2
    keep = (p > 0.05) & (p < 0.95)
    Z = (G[:, keep] - 2 * p[keep]) / np.sqrt(2 * p[keep] * (1 - p[keep]))
    K = Z @ Z.T / Z.shape[1]
    off = K[~np.eye(len(K), dtype=bool)]
    n_close = int((off > 0.35).sum() / 2)                      # pairs, not ordered pairs
    assert n_close >= cfg.n_sib_pairs * 0.5
    assert np.median(off) < 0.05                               # most pairs are unrelated


def test_principal_components_recover_the_true_populations(tiny):
    """The simulated structure has to be visible in the components, or correcting for it is vacuous."""
    meta, d = tiny["meta"], tiny["dir"]
    assert meta["pc_population_r2"] > 0.3
    pops = pd.read_csv(d / "truth_populations.tsv", sep="\t")
    cov = pd.read_csv(d / "covariates.tsv", sep="\t")
    assert (pops.IID == cov.IID).all()
    assert pops.population.nunique() == tiny["cfg"].n_populations
    means = cov.groupby(pops.population).PC1.mean()
    assert means.max() - means.min() > 0.5        # the groups sit apart on the first component


def test_planted_artefacts_are_present(tiny):
    meta = tiny["meta"]
    assert meta["n_bad_variants"] > 0 and meta["n_rare_variants"] > 0
    assert abs(meta["realised_pc1_r2_trait"] - tiny["cfg"].ancestry_r2) < 1e-6


def test_simulation_is_reproducible(tmp_path):
    a = simulate(SimConfig(n_samples=120, n_variants=400, n_causal=5, pca_thin=2, seed=5), tmp_path / "a")
    b = simulate(SimConfig(n_samples=120, n_variants=400, n_causal=5, pca_thin=2, seed=5), tmp_path / "b")
    assert a["observed_trait_sd"] == pytest.approx(b["observed_trait_sd"], rel=1e-12)
    assert (tmp_path / "a" / "cohort.bed").read_bytes() == (tmp_path / "b" / "cohort.bed").read_bytes()
    assert (tmp_path / "a" / "truth.tsv").read_text() == (tmp_path / "b" / "truth.tsv").read_text()
