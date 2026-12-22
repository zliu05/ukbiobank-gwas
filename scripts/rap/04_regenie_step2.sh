#!/usr/bin/env bash
# UNTESTED TEMPLATE - read scripts/rap/README.md first.
# regenie step 2: association tests, one job per chromosome, on the imputed BGEN files.
set -euo pipefail

PROJECT="${PROJECT:?}"
IMP_DIR="${IMP_DIR:-/Bulk/Imputation/UKB imputation from genotype}"

for CHR in $(seq 1 22); do
  dx run app-swiss-army-knife \
    -iin="${PROJECT}:${IMP_DIR}/ukb22828_c${CHR}_b0_v3.bgen" \
    -iin="${PROJECT}:${IMP_DIR}/ukb22828_c${CHR}_b0_v3.sample" \
    -iin="${PROJECT}:/pheno/phenotypes.tsv" \
    -iin="${PROJECT}:/pheno/covariates.tsv" \
    -iin="${PROJECT}:/gwas/ukb_height_step1_pred.list" \
    -iin="${PROJECT}:/gwas/ukb_height_step1_1.loco" \
    -icmd="
      regenie --step 2 \
        --bgen ukb22828_c${CHR}_b0_v3.bgen --sample ukb22828_c${CHR}_b0_v3.sample \
        --ref-first \
        --phenoFile phenotypes.tsv --phenoCol height \
        --covarFile covariates.tsv \
        --covarColList age,sex,array,PC1,PC2,PC3,PC4,PC5,PC6,PC7,PC8,PC9,PC10 \
        --catCovarList centre \
        --qt --bsize 400 --minMAC 20 --minINFO 0.8 \
        --pred ukb_height_step1_pred.list \
        --threads 16 --gz --out ukb_height_c${CHR}
    " \
    --instance-type mem2_ssd1_v2_x16 --destination "${PROJECT}:/gwas/" --brief -y
done

# Summary statistics can leave the platform only through UK Biobank's output checking
# route. Individual-level data cannot leave at all.
