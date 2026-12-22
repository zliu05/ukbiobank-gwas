"""The OLS backend is checked against an independent least-squares fit; regenie against the OLS one."""
import numpy as np
import pandas as pd
import pytest
from bed_reader import open_bed

from ukbgwas.gwas import DEFAULT_COVARS, RegenieConfig, regenie_available, run_ols, run_regenie
from ukbgwas.qc import run_qc, variant_stats


def _reference_fit(prefix, pheno_file, covar_file, j, covars):
    """One variant, fitted the long way with numpy's least squares."""
    fam = pd.read_csv(f"{prefix}.fam", sep=r"\s+", header=None,
                      names=["FID", "IID", "PAT", "MAT", "SEX", "PHENO"])
    ph = pd.read_csv(pheno_file, sep="\t").set_index("IID")
    cv = pd.read_csv(covar_file, sep="\t").set_index("IID")
    G = open_bed(f"{prefix}.bed").read(dtype="float64")
    g = G[:, j]
    g = np.where(np.isnan(g), np.nanmean(g), g)
    X = np.column_stack([np.ones(len(fam)), g] + [cv.loc[fam.IID, c].to_numpy(float) for c in covars])
    y = ph.loc[fam.IID, "height"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    cov = np.linalg.pinv(X.T @ X) * (resid @ resid) / dof
    se = np.sqrt(cov[1, 1])
    from scipy import stats
    return beta[1], se, 2 * stats.t.sf(abs(beta[1] / se), dof)


def test_ols_matches_least_squares(tiny):
    res = run_ols(tiny["prefix"], tiny["dir"] / "phenotypes.tsv",
                  tiny["dir"] / "covariates.tsv").set_index("SNP")
    bim = pd.read_csv(f"{tiny['prefix']}.bim", sep="\t", header=None, names=list("abcdef"))
    stats_ = variant_stats(tiny["prefix"])
    polymorphic = stats_.index[stats_.MAF > 0.05].to_numpy()
    for j in polymorphic[[0, 3, len(polymorphic) // 2, -1]]:
        b, se, p = _reference_fit(tiny["prefix"], tiny["dir"] / "phenotypes.tsv",
                                  tiny["dir"] / "covariates.tsv", j, DEFAULT_COVARS)
        row = res.loc[bim.b[j]]
        assert np.isclose(row.BETA, b, rtol=1e-8, atol=1e-10)
        assert np.isclose(row.SE, se, rtol=1e-8, atol=1e-10)
        assert np.isclose(row.P, p, rtol=1e-6, atol=1e-12)


def test_ols_respects_the_extract_list(tiny, tmp_path):
    run_qc(tiny["prefix"], tmp_path)
    keep = set(pd.read_csv(tmp_path / "qc_pass.snplist", header=None)[0])
    res = run_ols(tiny["prefix"], tiny["dir"] / "phenotypes.tsv",
                  tiny["dir"] / "covariates.tsv", extract=tmp_path / "qc_pass.snplist")
    assert set(res.SNP) == keep


def test_monomorphic_variants_are_dropped_not_reported(tiny):
    """A variant with no variance must not come back with a slope and a p-value."""
    stats_ = variant_stats(tiny["prefix"])
    mono = set(stats_.loc[stats_.MAF == 0, "SNP"])
    res = run_ols(tiny["prefix"], tiny["dir"] / "phenotypes.tsv", tiny["dir"] / "covariates.tsv")
    assert res.P.notna().all()
    assert not (set(res.SNP) & mono)


def test_dropping_covariates_changes_the_fit(tiny):
    full = run_ols(tiny["prefix"], tiny["dir"] / "phenotypes.tsv",
                   tiny["dir"] / "covariates.tsv", covariates=DEFAULT_COVARS)
    nopc = run_ols(tiny["prefix"], tiny["dir"] / "phenotypes.tsv",
                   tiny["dir"] / "covariates.tsv", covariates=["age", "sex", "array"])
    assert not np.allclose(full.P, nopc.P)


@pytest.mark.skipif(not regenie_available(), reason="regenie binary not on PATH")
def test_regenie_agrees_with_ols_on_the_effect_allele(tiny, tmp_path):
    """regenie must report the effect of the allele the .bed counts, not the other one."""
    run_qc(tiny["prefix"], tmp_path)
    res = run_regenie(tiny["prefix"], tiny["dir"] / "phenotypes.tsv", tiny["dir"] / "covariates.tsv",
                      tmp_path / "rg", extract=tmp_path / "step1.snplist",
                      extract_step2=tmp_path / "qc_pass.snplist",
                      cfg=RegenieConfig(bsize_step1=400, bsize_step2=200, force_step1=True))
    ols = run_ols(tiny["prefix"], tiny["dir"] / "phenotypes.tsv",
                  tiny["dir"] / "covariates.tsv", extract=tmp_path / "qc_pass.snplist")
    j = res.merge(ols, on="SNP", suffixes=("_rg", "_ols"))
    assert len(j) > 100
    assert (j.A1_rg == j.A1_ols).all()                       # regenie tests the counted allele
    assert np.allclose(j.A1FREQ_rg, j.A1FREQ_ols, atol=1e-6)
    assert np.corrcoef(j.BETA_rg, j.BETA_ols)[0, 1] > 0.8    # same signal, different model
