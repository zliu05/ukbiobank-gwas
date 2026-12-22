#!/usr/bin/env bash
# UNTESTED TEMPLATE - read scripts/rap/README.md first.
# regenie step 1: one whole-genome ridge model, fitted on the pruned variant set.
set -euo pipefail

PROJECT="${PROJECT:?}"

dx run app-swiss-army-knife \
  -iin="${PROJECT}:/qc/merged_pruned.bed" \
  -iin="${PROJECT}:/qc/merged_pruned.bim" \
  -iin="${PROJECT}:/qc/merged_pruned.fam" \
  -iin="${PROJECT}:/pheno/phenotypes.tsv" \
  -iin="${PROJECT}:/pheno/covariates.tsv" \
  -icmd="
    regenie --step 1 \
      --bed merged_pruned \
      --phenoFile phenotypes.tsv --phenoCol height \
      --covarFile covariates.tsv \
      --covarColList age,sex,array,PC1,PC2,PC3,PC4,PC5,PC6,PC7,PC8,PC9,PC10 \
      --catCovarList centre \
      --qt --bsize 1000 --lowmem --lowmem-prefix tmp_rg \
      --threads 16 --out ukb_height_step1
  " \
  --instance-type mem2_ssd1_v2_x16 --destination "${PROJECT}:/gwas/" --brief -y
