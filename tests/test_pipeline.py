"""The experiment itself: run the whole thing small, and check the findings it claims.

These are the assertions the README's results table rests on. The seed is fixed, so a
failure here means the pipeline changed, not that the run was unlucky.
"""
import json
from pathlib import Path

import pytest

from ukbgwas.gwas import regenie_available
from ukbgwas.pipeline import run

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    return run(ROOT / "config" / "ci_tiny.yaml", out), out


def test_outputs_exist(report):
    rep, out = report
    assert (out / "report.json").exists()
    for fig in ("manhattan_primary.png", "manhattan_naive.png", "qq.png", "effect_sizes.png", "pca.png"):
        assert (out / "figures" / fig).exists(), fig
    for name in rep["analyses"]:
        assert (out / f"sumstats_{name}.tsv.gz").exists()
    assert json.loads((out / "report.json").read_text())["analyses"]


def test_primary_analysis_is_calibrated(report):
    rep, _ = report
    main = rep["analyses"]["primary" if rep["regenie_used"] else "ols_pcs"]
    assert 0.90 <= main["lambda_gc"] <= 1.15


def test_primary_analysis_finds_causal_variants_and_nothing_else(report):
    rep, _ = report
    main = rep["analyses"]["primary" if rep["regenie_used"] else "ols_pcs"]
    assert main["n_lead_hits"] >= 2
    assert main["n_lead_hits_noncausal"] == 0
    assert main["beta_sign_concordance_detected"] == 1.0
    assert main["beta_pearson_r_detected"] > 0.8
    assert main["allele_orientation_mismatches"] == 0


def test_null_trait_gives_uniform_p_values(report):
    rep, _ = report
    null = rep["analyses"]["null"]
    assert null["n_genome_wide_significant"] == 0
    assert 0.90 <= null["lambda_gc"] <= 1.15
    assert null["ks_uniform_p"] > 0.01
    assert 0.03 < null["frac_p_below_0.05"] < 0.07


def test_ignoring_population_structure_inflates_the_test(report):
    rep, _ = report
    naive = rep["analyses"]["ols_naive"]
    main = rep["analyses"]["primary" if rep["regenie_used"] else "ols_pcs"]
    assert naive["lambda_gc"] > 1.5
    assert naive["lambda_gc"] > main["lambda_gc"] + 0.4


def test_qc_removed_the_planted_problems(report):
    rep, _ = report
    qc = rep["qc"]
    assert qc["variants_failing_maf"] > 0
    assert qc["variants_failing_geno"] > 0
    assert qc["variants_pass"] < qc["n_variants"]


@pytest.mark.skipif(not regenie_available(), reason="regenie binary not on PATH")
def test_regenie_was_the_engine(report):
    rep, _ = report
    assert rep["regenie_used"] is True
