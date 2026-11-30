# Data and code for: Comparative Analysis of Static Count Regression Models for Attack Flow Counts in the NF-UNSW-NB15-v3 Dataset

Muhammad Rido Wujudi, Ndaru Atmi Purnami, Muhammad Arib Alwansyah
Universitas Negeri Jakarta, Indonesia

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24672647.svg)](https://doi.org/10.5281/zenodo.24672647)

Archived, citable version: Zenodo, https://doi.org/10.5281/zenodo.24672647. This GitHub repository is the working copy; if the two differ, the Zenodo record is the version used for the article.

This repository contains the per-minute data and the complete analysis code that reproduce every table, figure, and number in the
article above (revised version submitted to CAKRAWALA, 2026). The study compares Poisson, negative binomial, zero-inflated, hurdle,
and beta-binomial models for the number of attack-labeled flows per minute in NF-UNSW-NB15-v3, verifies the zero counts against the
original UNSW-NB15 records, and shows how a single block of zeros affects likelihood-ratio and AIC evidence.

## Contents

This repository contains the same files as the Zenodo record (where they are packed in `reproduction_package.zip`):

| Path | Content |
|---|---|
| `data/V20_fitur_per_menit_per_label.csv` | Per-minute aggregates of NF-UNSW-NB15-v3 by label (0 = benign, 1 = attack): number of flows, flows with unknown L7 protocol, and sums and counts of six flow features. Input of all notebooks. |
| `data/cache_data_asli/R04_netflow_per_menit_subnet_label.csv` | NetFlow-v3 flows per minute by attacker-subnet involvement, label, and attack category. |
| `data/cache_data_asli/R05_unsw_asli_per_menit.csv` | Original UNSW-NB15 records per minute by label and attack category. |
| `data/cache_data_asli/R05c_ground_truth_ringkas.csv.gz` | Start time, end time, and category of the 174,347 ground-truth events of UNSW-NB15. |
| `hasil/N00_data_utama_untuk_R.csv` | Analysis sample (n = 1,439): attack flows, total flows, log exposure, session indicator, and seven standardized lagged non-attack covariates. |
| `pustaka_count.py`, `pustaka_revisi.py` | Python functions for data preparation, model estimation, prediction, and tests. |
| `00_…ipynb` – `11_…ipynb` | Notebooks (see the map below). Comments and headings are in Indonesian; code and variable names are self-explanatory. |
| `hasil/` | All outputs (CSV tables, figures) as produced by the notebooks. |
| `jalankan_semua.py`, `JALANKAN_SEMUA.bat`, `requirements.txt` | Run everything in one command. |

## How to reproduce

```
pip install -r requirements.txt
python jalankan_semua.py
```

This checks the environment and runs notebooks 01–09 and 11 in order in fresh kernels (about 35 minutes on the test machine).
Notebook 10 cross-checks the main fits in R (kernel `ir`, package `pscl`) and is run separately after notebook 02.
Notebook 00 rebuilds `data/V20…` from the raw `NF-UNSW-NB15-v3.csv` and is optional.
Reference versions: Python 3.13, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2; R 4.5.1, pscl 1.5.9.

## Map from the article to the notebooks

| Article | Notebook | Output in `hasil/` |
|---|---|---|
| Section 2.1: sessions, attack-free period, conversion artifacts, time alignment | 01 | `R01`–`R03`, `R05b` |
| Section 2.1: attack counts in the original data and NetFlow-v3; partially converted minutes | 03 §7; 04 §2 | `P06`; `Q02` |
| Section 2.2: starting values and convergence; R cross-check | 03 §4, 04 §4; 10 | `P04`, `Q05`; `R13_cek_silang_pscl` |
| Tables 1–10; Vuong statistic; flow composition | 02 | `N00`–`N10`, `N12` |
| Figure 1 | 06 | `G01_deret_waktu_dua_sesi` |
| Section 3.4: rolling origin, leave-one-session-out | 03 §1–2; 04 §5 | `P01`, `P02`; `Q06` |
| Section 3.5: out-of-sample evaluation of dynamic models | 04 §1 | `Q01`, `Q01b` |
| Table 11 and Figure 2 (simulation) | 05; 06 | `R60`, `R61`; `G04_simulasi_EN` |
| Section 3.8: robustness checks, including non-attack exposure | 03, 04, 07, 08, 09, 11 | `P03`, `P05`, `Q03`, `Q04`, `R72`, `R41`, `R16`, `P11` |

Some markdown cells in the notebooks are working notes from the revision (for example, "Kalimat untuk naskah", i.e. draft sentences for the manuscript); section and table numbers in those notes may refer to earlier drafts. The map above is authoritative.

## Source data and licenses

The data in this record are derived aggregates of two public datasets, which are not redistributed here:

- NF-UNSW-NB15-v3: M. Luay et al., The University of Queensland, 2025, doi:10.48610/6e0eda1; described in M. Luay et al., IEEE Access, vol. 14, pp. 66899–66913, 2026, doi:10.1109/ACCESS.2026.3688204.
- UNSW-NB15: N. Moustafa and J. Slay, UNSW Canberra, 2015, doi:10.1109/MilCIS.2015.7348942.

Users of the derived data must also respect the terms of use of these source datasets and cite them.
The code is released under the MIT License, and the derived data under CC BY-NC-SA 4.0 (see `LICENSE.txt`).

## Citation

Please cite the article and this record (see `CITATION.cff`):

M. R. Wujudi, N. A. Purnami, and M. A. Alwansyah, “Data and code for: Comparative Analysis of Static Count Regression Models for Attack Flow Counts in the NF-UNSW-NB15-v3 Dataset,” Zenodo, 2026, doi: 10.5281/zenodo.24672647.
