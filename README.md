# Subgroup accuracy and calibration of published polygenic scores in the Taiwan Biobank

Analysis code for a pre-specified evaluation of 69 PGS Catalog scores for 32 traits in
unrelated Taiwan Biobank (TWB) participants: accuracy (incremental R², AUC) and calibration
(prediction-interval coverage, observed/expected ratio, calibration slope) by sex, age,
education and genetic principal-component strata, followed by recalibration within the cohort
and in later recruits.

**This repository contains code only.** It holds no genotypes, phenotypes, sample identifiers,
per-person scores or result tables. Individual-level TWB data are available only through the
Taiwan Biobank application procedure.

## Layout

All code is in `02_程式/` (the folder names are those used when the analysis was run and are
referenced by the scripts; comments and console messages are in Traditional Chinese).

| Folder | Content |
|---|---|
| `00_inventory/` | Aggregate inventory of genotype and phenotype files |
| `01_prs_selection/`, `02_power/` | Metadata-only score selection; power approximation |
| `03_scores/` | Download and verification of PGS Catalog scoring files; phenotype mapping |
| `04_phenotype/` | Analysis table and the participant counts frozen before scoring |
| `05_scoring/` | Streaming scoring engine, an independent re-implementation, dual-array comparison, tests |
| `06_analysis/` | Main analysis, inference, sensitivity and post hoc analyses, tests |
| `07_recalibration/` | Recalibration models and the later-recruit evaluation, tests |
| `08_tables_figures/` | Tables, figures and output checks (completeness, small-cell masking scan) |
| `09_review/` | Assembly of aggregate-only review packages |
| `config.py` | All paths and fixed constants |
| `run_all.sh` | Single entry point (`bash run_all.sh [first step]`) |
| `README_重現.md` | Step-by-step reproduction notes (inputs, outputs, run times) |

## Requirements

Python 3.10 with the packages in `requirements.txt`. PLINK is not needed. The full run took
about 45–55 hours on 12 cores with about 8 GB of memory.

## Running

1. Obtain TWB individual-level data and set the paths in `02_程式/config.py` (`PROJECT`, `RAW`,
   `WORK`, `DERIVED`). A few helper scripts contain the original absolute project path and need
   the same change.
2. `bash 02_程式/run_all.sh` runs every step; `bash 02_程式/run_all.sh N` starts from step N.
3. The scoring files are downloaded from the PGS Catalog in step 2 (about 0.94 GiB).

Tests that need no TWB data (synthetic data): `05_scoring/tests/run_tests.py`,
`06_analysis/tests/`, `07_recalibration/tests/`.

## Data protection

Every output written outside the restricted working directory is aggregate, and cells with
fewer than 10 persons are masked (`config.MIN_CELL`). Per-person derived files are written only
under `config.DERIVED`.

## Licence

MIT (see `LICENSE`).
