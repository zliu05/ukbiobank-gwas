"""Association testing: regenie (the analysis) and a plain per-variant OLS (the comparison).

regenie fits a whole-genome ridge model in step 1 and uses its leave-one-chromosome-out
predictions as an offset in step 2, which absorbs both population structure and
relatedness. The OLS backend fits one variant at a time with whatever covariates it is
given; running it without principal components is how this repo demonstrates the
inflation that structure causes.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .plinkio import read_blocks

DEFAULT_COVARS = ["age", "sex", "array"] + [f"PC{i}" for i in range(1, 11)]


@dataclass
class RegenieConfig:
    binary: str = "regenie"
    bsize_step1: int = 1000
    bsize_step2: int = 400
    threads: int = 2
    apply_rint: bool = False   # rank-inverse-normalise the trait; common for skewed UKB traits
    force_step1: bool = False  # regenie refuses tiny step-1 sets without this


def regenie_available(binary: str = "regenie") -> bool:
    return shutil.which(binary) is not None


def _run(cmd: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    log.write_text(f"$ {' '.join(cmd)}\n\n{res.stdout}\n{res.stderr}")
    if res.returncode != 0:
        tail = "\n".join((res.stdout + res.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"{cmd[0]} failed (exit {res.returncode}); see {log}\n{tail}")


def run_regenie(prefix: str | Path, pheno: str | Path, covar: str | Path, outdir: str | Path,
                phenotype: str = "height", covariates: list[str] | None = None,
                extract: str | Path | None = None, extract_step2: str | Path | None = None,
                keep: str | Path | None = None, cfg: RegenieConfig = RegenieConfig()) -> pd.DataFrame:
    """Run regenie step 1 then step 2; return the step-2 summary statistics.

    `extract` is the thinned step-1 variant set; `extract_step2` is the QC-passing set
    tested in step 2. regenie applies its own minimum minor-allele-count filter on top.
    """
    out = Path(outdir)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    covariates = covariates or DEFAULT_COVARS
    common = ["--bed", str(prefix), "--phenoFile", str(pheno), "--phenoCol", phenotype,
              "--covarFile", str(covar), "--covarColList", ",".join(covariates),
              "--qt", "--threads", str(cfg.threads)]
    if keep:
        common += ["--keep", str(keep)]

    step1 = [cfg.binary, "--step", "1", *common, "--bsize", str(cfg.bsize_step1),
             "--lowmem", "--lowmem-prefix", str(out / "tmp_step1"), "--out", str(out / "step1")]
    if extract:
        step1 += ["--extract", str(extract)]
    if cfg.apply_rint:
        step1 += ["--apply-rint"]
    if cfg.force_step1:
        step1 += ["--force-step1"]
    _run(step1, out / "logs" / "regenie_step1.log")

    step2 = [cfg.binary, "--step", "2", *common, "--bsize", str(cfg.bsize_step2),
             "--pred", str(out / "step1_pred.list"), "--out", str(out / "step2")]
    if extract_step2:
        step2 += ["--extract", str(extract_step2)]
    if cfg.apply_rint:
        step2 += ["--apply-rint"]
    _run(step2, out / "logs" / "regenie_step2.log")

    res = pd.read_csv(out / f"step2_{phenotype}.regenie", sep=r"\s+")
    res = res.rename(columns={"ID": "SNP", "CHROM": "CHR", "GENPOS": "BP", "ALLELE1": "A1"})
    res["P"] = np.power(10.0, -res["LOG10P"])
    return res


def run_ols(prefix: str | Path, pheno: str | Path, covar: str | Path,
            phenotype: str = "height", covariates: list[str] | None = None,
            extract: str | Path | None = None, block: int = 2000) -> pd.DataFrame:
    """Per-variant OLS of the trait on dosage plus covariates, using exact residual algebra.

    The trait and every variant are projected onto the orthogonal complement of the
    covariate matrix; the slope and its standard error are then read off the residuals,
    which is algebraically identical to fitting each variant in a full model.
    Missing dosages are mean-imputed, as plink2 and regenie both do.
    """
    prefix = Path(prefix)
    covariates = DEFAULT_COVARS if covariates is None else covariates
    fam = pd.read_csv(f"{prefix}.fam", sep=r"\s+", header=None,
                      names=["FID", "IID", "PAT", "MAT", "SEX", "PHENO"])
    bim = pd.read_csv(f"{prefix}.bim", sep="\t", header=None,
                      names=["CHR", "SNP", "CM", "BP", "A1", "A2"])
    ph = pd.read_csv(pheno, sep=r"\s+").set_index("IID")
    cv = pd.read_csv(covar, sep=r"\s+").set_index("IID")
    y = ph.loc[fam.IID, phenotype].to_numpy(float)
    C = np.column_stack([np.ones(len(fam))] + ([cv.loc[fam.IID, c].to_numpy(float) for c in covariates] if covariates else []))

    Q, _ = np.linalg.qr(C)                       # orthonormal basis of the covariate space
    yr = y - Q @ (Q.T @ y)
    dof = len(y) - C.shape[1] - 1
    wanted = None
    if extract:
        wanted = set(pd.read_csv(extract, header=None)[0])

    rows = []
    for start, G in read_blocks(prefix, block):
        sel = np.arange(start, start + G.shape[0])
        if wanted is not None:
            mask = bim.SNP.to_numpy()[sel]
            take = np.array([s in wanted for s in mask])
            if not take.any():
                continue
            sel, G = sel[take], G[take]
        mean = np.nanmean(G, axis=1, keepdims=True)
        G = np.where(np.isnan(G), mean, G)
        a1freq = mean.ravel() / 2
        Gr = G.T - Q @ (Q.T @ G.T)               # samples x variants, covariate-residualised
        gtg = np.einsum("ij,ij->j", Gr, Gr)
        beta = (Gr.T @ yr) / np.maximum(gtg, 1e-12)
        rss = (yr @ yr) - beta ** 2 * gtg
        se = np.sqrt(np.maximum(rss, 0.0) / dof / np.maximum(gtg, 1e-12))
        with np.errstate(divide="ignore", invalid="ignore"):
            p = 2 * stats.t.sf(np.abs(beta / se), dof)
        # A variant with no variance left after the covariates carries no information; the
        # usual tools drop it rather than report a slope, and so does this one.
        degenerate = gtg <= 1e-8
        beta, se, p = (np.where(degenerate, np.nan, x) for x in (beta, se, p))
        rows.append(pd.DataFrame({"SNP": bim.SNP.to_numpy()[sel], "CHR": bim.CHR.to_numpy()[sel],
                                  "BP": bim.BP.to_numpy()[sel], "A1": bim.A1.to_numpy()[sel],
                                  "A1FREQ": a1freq, "N": len(y), "BETA": beta, "SE": se, "P": p}))
    res = pd.concat(rows, ignore_index=True)
    res["LOG10P"] = -np.log10(np.maximum(res.P, np.finfo(float).tiny))
    return res.dropna(subset=["P"]).reset_index(drop=True)
