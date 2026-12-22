#!/usr/bin/env bash
# UNTESTED TEMPLATE - read scripts/rap/README.md first.
# plink2 QC on the genotyping array data. The thresholds match src/ukbgwas/qc.py, so the
# demo and a real run filter on the same rules.
set -euo pipefail

PROJECT="${PROJECT:?}"
GENO_DIR="${GENO_DIR:-/Bulk/Genotype Results/Genotype calls}"   # ukb22418_c${CHR}_b0_v2.{bed,bim,fam}
CHR="${CHR:?set CHR, e.g. 1}"

dx run app-swiss-army-knife \
  -iin="${PROJECT}:${GENO_DIR}/ukb22418_c${CHR}_b0_v2.bed" \
  -iin="${PROJECT}:${GENO_DIR}/ukb22418_c${CHR}_b0_v2.bim" \
  -iin="${PROJECT}:${GENO_DIR}/ukb22418_c${CHR}_b0_v2.fam" \
  -icmd="
    plink2 --bfile ukb22418_c${CHR}_b0_v2 \
           --maf 0.01 --geno 0.02 --hwe 1e-15 --mind 0.02 \
           --write-snplist --write-samples --no-id-header \
           --out qc_pass_c${CHR} &&
    plink2 --bfile ukb22418_c${CHR}_b0_v2 \
           --extract qc_pass_c${CHR}.snplist \
           --indep-pairwise 1000 100 0.9 \
           --out pruned_c${CHR}
  " \
  --instance-type mem1_ssd1_v2_x16 --destination "${PROJECT}:/qc/" --brief -y

# The step-1 set is the union of the per-chromosome pruned lists, capped at a few hundred
# thousand variants. regenie's own documentation suggests roughly 500k or fewer here.
