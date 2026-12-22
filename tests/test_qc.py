"""QC must remove what it claims to remove, and its statistics must be right."""
import numpy as np
import pandas as pd
from scipy import stats

from ukbgwas.qc import QCConfig, hwe_chisq_p, run_qc, sample_missingness, variant_stats


def test_variant_stats_match_a_direct_read(tiny):
    from bed_reader import open_bed
    v = variant_stats(tiny["prefix"])
    G = open_bed(str(tiny["dir"] / "cohort.bed")).read(dtype="float32")
    seen = ~np.isnan(G)
    assert np.allclose(v.F_MISS, 1 - seen.mean(0), atol=1e-12)
    freq = np.nansum(G, axis=0) / (2 * seen.sum(0))
    assert np.allclose(v.A1_FREQ, freq, atol=1e-12)
    assert np.allclose(v.MAF, np.minimum(freq, 1 - freq), atol=1e-12)
    counts = v[["N_HOM_A1", "N_HET", "N_HOM_A2"]].sum(axis=1).to_numpy()
    assert (counts == seen.sum(0)).all()


def test_hwe_matches_a_hand_computed_chi_square():
    # 100 AA, 200 Aa, 700 aa: p(A) = 0.2, so the heterozygote count is far from expectation
    obs = np.array([100, 200, 700])
    n, p = obs.sum(), (2 * 100 + 200) / 2000
    exp = np.array([n * p ** 2, 2 * n * p * (1 - p), n * (1 - p) ** 2])
    expected_p = stats.chi2.sf(((obs - exp) ** 2 / exp).sum(), 1)
    got = hwe_chisq_p(np.array([100]), np.array([200]), np.array([700]))[0]
    assert np.isclose(got, expected_p)
    assert got < 1e-20
    # a sample in Hardy-Weinberg proportions must not be flagged
    assert hwe_chisq_p(np.array([250]), np.array([500]), np.array([250]))[0] > 0.99
    assert hwe_chisq_p(np.array([0]), np.array([0]), np.array([0]))[0] == 1.0


def test_sample_missingness_matches_a_direct_read(tiny):
    from bed_reader import open_bed
    s = sample_missingness(tiny["prefix"])
    G = open_bed(str(tiny["dir"] / "cohort.bed")).read(dtype="float32")
    assert np.allclose(s.F_MISS, np.isnan(G).mean(1), atol=1e-12)


def test_filters_remove_the_right_variants(tiny, tmp_path):
    cfg = QCConfig()
    summary = run_qc(tiny["prefix"], tmp_path, cfg)
    v = pd.read_csv(tmp_path / "variant_qc.tsv", sep="\t")
    kept = set(pd.read_csv(tmp_path / "qc_pass.snplist", header=None)[0])
    assert summary["variants_pass"] == len(kept) == int(v.PASS.sum())
    assert (v.loc[v.SNP.isin(kept), "MAF"] >= cfg.maf).all()
    assert (v.loc[v.SNP.isin(kept), "F_MISS"] <= cfg.geno).all()
    assert (v.loc[v.SNP.isin(kept), "HWE_P"] >= cfg.hwe).all()
    # the simulator plants badly genotyped variants, and QC must catch them
    assert summary["variants_failing_geno"] >= 1
    assert summary["variants_failing_maf"] >= 1
    step1 = set(pd.read_csv(tmp_path / "step1.snplist", header=None)[0])
    assert step1 and step1 <= set(v.loc[v.MAF >= cfg.step1_maf, "SNP"])


def test_step1_set_is_capped(tiny, tmp_path):
    summary = run_qc(tiny["prefix"], tmp_path, QCConfig(step1_max_variants=50))
    assert summary["step1_variants"] == 50
