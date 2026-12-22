"""End-to-end demo: simulate, QC, run four analyses, compare them with the truth.

The four analyses are the experiment. Each one is the same data under a different model,
so the differences between them are attributable to the model alone:

  primary       height       regenie, 10 PCs      whole-genome model; structure and
                                                  relatedness both absorbed
  ols_pcs       height       OLS, 10 PCs          structure handled, relatedness not
  ols_naive     height       OLS, no PCs          neither handled: the inflated comparison
  null          height_null  regenie, 10 PCs      no causal variants: calibration check

Expectations, asserted by `tests/test_pipeline.py`: the primary analysis is calibrated and
recovers the larger simulated effects; the naive analysis is inflated; the null analysis
produces uniform p-values and essentially no hits.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from . import plotting, summarize
from .gwas import DEFAULT_COVARS, RegenieConfig, regenie_available, run_ols, run_regenie
from .qc import QCConfig, run_qc
from .simulate import SimConfig, simulate

NO_PC_COVARS = ["age", "sex", "array"]


def load_config(path: str | Path) -> tuple[SimConfig, QCConfig, RegenieConfig]:
    raw = yaml.safe_load(Path(path).read_text())
    return (SimConfig(**raw.get("simulation", {})),
            QCConfig(**raw.get("qc", {})),
            RegenieConfig(**raw.get("regenie", {})))


def run(config: str | Path, outdir: str | Path, skip_regenie: bool = False) -> dict:
    sim_cfg, qc_cfg, rg_cfg = load_config(config)
    out = Path(outdir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    timings, t0 = {}, time.time()

    t = time.time()
    meta = simulate(sim_cfg, out / "data")
    timings["simulate_s"] = round(time.time() - t, 1)

    data, prefix = out / "data", out / "data" / "cohort"
    pheno, covar = data / "phenotypes.tsv", data / "covariates.tsv"
    truth = pd.read_csv(data / "truth.tsv", sep="\t")

    t = time.time()
    qc = run_qc(prefix, out / "qc", qc_cfg)
    timings["qc_s"] = round(time.time() - t, 1)
    keep = out / "qc" / "qc_pass.snplist"
    step1 = out / "qc" / "step1.snplist"

    results: dict[str, pd.DataFrame] = {}
    use_regenie = regenie_available(rg_cfg.binary) and not skip_regenie
    if use_regenie:
        for name, trait in (("primary", "height"), ("null", "height_null")):
            t = time.time()
            results[name] = run_regenie(prefix, pheno, covar, out / f"regenie_{name}",
                                        phenotype=trait, covariates=DEFAULT_COVARS,
                                        extract=step1, extract_step2=keep, cfg=rg_cfg)
            timings[f"regenie_{name}_s"] = round(time.time() - t, 1)

    t = time.time()
    results["ols_pcs"] = run_ols(prefix, pheno, covar, "height", DEFAULT_COVARS, extract=keep)
    results["ols_naive"] = run_ols(prefix, pheno, covar, "height", NO_PC_COVARS, extract=keep)
    if not use_regenie:
        results["null"] = run_ols(prefix, pheno, covar, "height_null", DEFAULT_COVARS, extract=keep)
    timings["ols_s"] = round(time.time() - t, 1)

    report = {"config_file": str(config), "regenie_used": use_regenie,
              "simulation": meta, "qc": qc, "analyses": {}, "timings_s": timings}
    merged_primary = None
    for name, res in results.items():
        res.to_csv(out / f"sumstats_{name}.tsv.gz", sep="\t", index=False)
        if name == "null":
            report["analyses"][name] = summarize.null_calibration(res)
        else:
            stats_, merged = summarize.compare_with_truth(res, truth)
            report["analyses"][name] = stats_
            if name in ("primary", "ols_pcs") and merged_primary is None:
                merged_primary = merged
                primary_name = name

    main = results.get("primary", results["ols_pcs"])
    main_label = "regenie" if "primary" in results else "OLS with 10 PCs"
    causal = set(truth.SNP)
    lam = summarize.lambda_gc(main)
    n = int(main.N.max())
    plotting.manhattan(main, out / "figures" / "manhattan_primary.png",
                       f"{report['analyses'][('primary' if 'primary' in results else 'ols_pcs')]['n_lead_hits_causal']}"
                       f" of {report['analyses'][('primary' if 'primary' in results else 'ols_pcs')]['n_lead_hits']}"
                       f" lead hits are simulated causal variants"
                       f"  ({main_label}, N = {n:,}, $\\lambda_{{GC}}$ = {lam:.2f})", causal)
    plotting.manhattan(results["ols_naive"], out / "figures" / "manhattan_naive.png",
                       "Dropping the principal components scatters significance across the genome"
                       f"  (OLS, no PCs, N = {n:,}, $\\lambda_{{GC}}$ = {summarize.lambda_gc(results['ols_naive']):.2f})",
                       causal)
    plotting.pca(pd.read_csv(covar, sep="\t"), pd.read_csv(data / "truth_populations.tsv", sep="\t"),
                 out / "figures" / "pca.png",
                 f"The components separate the {sim_cfg.n_populations} simulated subpopulations "
                 f"($F_{{ST}}$ = {sim_cfg.fst})")
    qq_sets = {main_label: main, "OLS with 10 PCs": results["ols_pcs"],
               "OLS, no PCs": results["ols_naive"], "null trait": results["null"]}
    plotting.qq(qq_sets, out / "figures" / "qq.png",
                "Only the uncorrected model is inflated")
    if merged_primary is not None and len(merged_primary) >= 3:
        plotting.effect_sizes(merged_primary, out / "figures" / "effect_sizes.png",
                              f"Estimated effects track the simulated ones ({main_label})")

    report["timings_s"]["total_s"] = round(time.time() - t0, 1)
    summarize.write_report(out / "report.json", report)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the simulated UKB-like GWAS demo.")
    ap.add_argument("--config", default="config/demo_small.yaml")
    ap.add_argument("--outdir", default="run")
    ap.add_argument("--skip-regenie", action="store_true",
                    help="use the OLS backend only (no regenie binary needed)")
    a = ap.parse_args(argv)
    rep = run(a.config, a.outdir, a.skip_regenie)
    print(json.dumps({"analyses": rep["analyses"], "timings_s": rep["timings_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
