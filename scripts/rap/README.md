# Running this on real UK Biobank data

**These scripts have never been run.** They are written from UK Biobank and DNAnexus
documentation as a starting point, not as a tested pipeline. Treat every field ID, path
and flag as something to check against your own project before you spend compute on it.

Real UK Biobank genotypes and phenotypes cannot be stored in this repository, or in any
public repository. They are available only to approved researchers, and only inside the
Research Analysis Platform (RAP). Nothing in `../../config/demo_small.yaml` or
`../../run/` is UK Biobank data.

## What you need first

1. An approved UK Biobank application, and a RAP project holding your dataset.
2. `dx-toolkit` installed locally (`pip install dxpy`) and `dx login`.
3. A note of your project's dataset record, e.g. `app<NNNNN>_<date>.dataset`.

## Order of the scripts

| Script | What it does | Roughly |
|---|---|---|
| `01_extract_phenotypes.sh` | pulls the trait and covariate fields into a table | minutes |
| `02_qc.sh` | plink2 sample and variant QC, and the step-1 variant set | an hour or two |
| `03_regenie_step1.sh` | whole-genome ridge model on the pruned set | hours, scales with N |
| `04_regenie_step2.sh` | association tests, one job per chromosome | hours in parallel |

Costs are real: RAP is billed per instance-hour, so start on one chromosome.
<a href="https://www.ukbiobank.ac.uk/enable-your-research/research-analysis-platform">UK Biobank's RAP page</a>
states that new researchers get a small amount of starting credit and then need a billing
account; at the time of writing that page also says the platform is closed while changes
are made, so check it before planning work.

## Field IDs used

| Field | Name | Used as |
|---|---|---|
| 50 | Standing height | trait |
| 31 | Sex | covariate |
| 21022 | Age at recruitment | covariate |
| 22000 | Genotype measurement batch | covariate (array indicator) |
| 54 | UK Biobank assessment centre | covariate |
| 22009 | Genetic principal components | covariates PC1-PC10 |
| 22006 | Genetic ethnic grouping | ancestry subset, if you use one |
| 22019 | Sex chromosome aneuploidy | exclusion |
| 22027 | Outliers for heterozygosity or missing rate | exclusion |
| 22021 | Genetic kinship to other participants | relatedness handling |

Withdrawn participants must be removed on every run, from the current withdrawal list
your application receives. That is a condition of access, not an optimisation.
