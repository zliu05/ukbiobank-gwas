"""Figure style and the two standard GWAS plots.

Sizes are set for a full-page width (183 mm) so the smallest text stays at 7 pt in print.
Colours are from a colour-vision-safe set.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREY, DARK = "#0072B2", "#D55E00", "#BBBBBB", "#444444"
GW_LINE = 5e-8


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 400, "savefig.bbox": "tight",
        "font.size": 9, "axes.labelsize": 8, "axes.titlesize": 9, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _genome_position(res: pd.DataFrame):
    """Cumulative base-pair position for a Manhattan x-axis, plus per-chromosome tick centres."""
    r = res.sort_values(["CHR", "BP"]).copy()
    offset, ticks, labels, running = {}, [], [], 0.0
    for c, g in r.groupby("CHR"):
        offset[c] = running
        ticks.append(running + g.BP.max() / 2)
        # the short chromosomes sit too close together for every label to be readable
        labels.append(str(int(c)) if c <= 18 or c % 2 == 0 else "")
        running += g.BP.max() * 1.01
    r["gpos"] = r.BP + r.CHR.map(offset)
    return r, ticks, labels


def manhattan(res: pd.DataFrame, path: str | Path, title: str, causal: set[str] | None = None,
              annotate_causal: bool = True) -> None:
    apply_style()
    r, ticks, labels = _genome_position(res)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    y = -np.log10(np.maximum(r.P, np.finfo(float).tiny))
    odd = (r.CHR % 2 == 1).to_numpy()
    ax.scatter(r.gpos[odd], y[odd], s=2, c=DARK, linewidths=0, rasterized=True)
    ax.scatter(r.gpos[~odd], y[~odd], s=2, c=GREY, linewidths=0, rasterized=True)
    if causal and annotate_causal:
        hit = r.SNP.isin(causal).to_numpy()
        ax.scatter(r.gpos[hit], y[hit], s=14, facecolors="none", edgecolors=ORANGE, linewidths=0.8,
                   label=f"simulated causal variant (n = {int(hit.sum())})")
        ax.legend(loc="upper right", markerscale=1.0, handletextpad=0.2)
    ax.axhline(-np.log10(GW_LINE), color=BLUE, lw=0.8, ls=(0, (4, 2)))
    ax.text(ax.get_xlim()[1], -np.log10(GW_LINE), "  p = 5e-8", color=BLUE, va="center", fontsize=7)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=7)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("chromosome")
    ax.set_ylabel(r"$-\log_{10} p$")
    ax.set_title(title)
    ax.margins(x=0.01)
    fig.savefig(path)
    plt.close(fig)


def qq(results: dict[str, pd.DataFrame], path: str | Path, title: str) -> None:
    """Quantile-quantile plot of one or more result sets, each labelled with its lambda_GC."""
    from .summarize import lambda_gc

    apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    colours = [BLUE, ORANGE, DARK, GREY]
    lim = exp_max = 0
    for (name, res), col in zip(results.items(), colours):
        p = np.sort(np.maximum(res.P.to_numpy(), np.finfo(float).tiny))
        exp = -np.log10((np.arange(1, p.size + 1) - 0.5) / p.size)
        obs = -np.log10(p)
        ax.plot(exp, obs, ".", ms=2, color=col, label=f"{name} ($\\lambda_{{GC}}$ = {lambda_gc(res):.2f})")
        lim, exp_max = max(lim, obs.max()), max(exp_max, exp.max())
    ax.plot([0, exp_max], [0, exp_max], lw=0.8, color="#888888")
    ax.set_xlim(0, exp_max * 1.05)
    ax.set_ylim(0, lim * 1.05)
    ax.set_xlabel(r"expected $-\log_{10} p$")
    ax.set_ylabel(r"observed $-\log_{10} p$")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def effect_sizes(merged: pd.DataFrame, path: str | Path, title: str) -> None:
    """Estimated against simulated effect size for the causal variants."""
    apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    sig = merged.P < GW_LINE
    ax.errorbar(merged.true_beta_sd_units[~sig], merged.BETA[~sig], yerr=merged.SE[~sig], fmt="o",
                ms=3, lw=0.6, color=GREY, label=f"not significant (n = {int((~sig).sum())})")
    ax.errorbar(merged.true_beta_sd_units[sig], merged.BETA[sig], yerr=merged.SE[sig], fmt="o",
                ms=3, lw=0.6, color=BLUE, label=f"p < 5e-8 (n = {int(sig.sum())})")
    lo = float(min(merged.true_beta_sd_units.min(), merged.BETA.min()))
    hi = float(max(merged.true_beta_sd_units.max(), merged.BETA.max()))
    ax.plot([lo, hi], [lo, hi], lw=0.8, color="#888888", zorder=0)
    ax.set_xlabel("simulated effect (cm per allele)")
    ax.set_ylabel("estimated effect (cm per allele)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def pca(cov: pd.DataFrame, populations: pd.DataFrame, path: str | Path, title: str) -> None:
    """First two components, coloured by the simulated subpopulation.

    Real data has no true label to colour by; this panel exists to show that the components
    the analysis adjusts for are the structure that was put in.
    """
    apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    merged = cov.merge(populations, on=["FID", "IID"])
    for k, col in zip(sorted(merged.population.unique()), [BLUE, ORANGE, DARK, GREY]):
        g = merged[merged.population == k]
        ax.scatter(g.PC1, g.PC2, s=3, color=col, linewidths=0, alpha=0.7,
                   label=f"population {k} (n = {len(g):,})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)
    ax.legend(loc="best", markerscale=2.5)
    fig.savefig(path)
    plt.close(fig)
