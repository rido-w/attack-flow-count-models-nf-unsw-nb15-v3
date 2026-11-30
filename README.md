# Data and code for: Comparative Analysis of Static Count Regression Models for Attack Flow Counts in the NF-UNSW-NB15-v3 Dataset

Muhammad Rido Wujudi, Ndaru Atmi Purnami, Muhammad Arib Alwansyah
Universitas Negeri Jakarta, Indonesia

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24672647.svg)](https://doi.org/10.5281/zenodo.24672647)

Archived, citable version: Zenodo, https://doi.org/10.5281/zenodo.24672647.
Working copy: GitHub, https://github.com/rido-w/attack-flow-count-models-nf-unsw-nb15-v3.
If the two differ, the Zenodo record is the version used for the article.

This package contains the per-minute data and the complete analysis code that reproduce every table, figure, and number in the
article above (revised version submitted to CAKRAWALA, 2026). The study compares Poisson, negative binomial, zero-inflated, hurdle,
and beta-binomial models for the number of attack-labeled flows per minute in NF-UNSW-NB15-v3, verifies the zero counts against the
original UNSW-NB15 records, and shows how a single block of zeros affects likelihood-ratio and AIC evidence.

## How to reproduce

```
pip install -r requirements.txt
python run_all.py
```

On Windows you can also double-click `RUN_ALL.bat`. The script checks the environment and then runs notebooks 01–09 and 11 in order,
each in a fresh kernel, and saves their outputs (about 35 minutes on the test machine; 2–3 times longer on a laptop).
A summary is written to `hasil/LOG_run_all.csv`. Close open notebook tabs in Jupyter/VS Code before running the script.

- Notebook 10 cross-checks the main fits in R (kernel `ir`, package `pscl`) and is run separately after notebook 02.
- Notebook 00 rebuilds `data/V20…` from the raw `NF-UNSW-NB15-v3.csv` and is optional.
- Reference versions: Python 3.13, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2; R 4.5.1, pscl 1.5.9.

## Contents

| Path | Content |
|---|---|
| `data/V20_fitur_per_menit_per_label.csv` | Per-minute aggregates of NF-UNSW-NB15-v3 by label (0 = benign, 1 = attack): number of flows, flows with unknown L7 protocol, and sums and counts of six flow features. Input of all notebooks. |
| `data/cache_data_asli/R04_netflow_per_menit_subnet_label.csv` | NetFlow-v3 flows per minute by attacker-subnet involvement, label, and attack category. |
| `data/cache_data_asli/R05_unsw_asli_per_menit.csv` | Original UNSW-NB15 records per minute by label and attack category. |
| `data/cache_data_asli/R05c_ground_truth_ringkas.csv.gz` | Start time, end time, and category of the 174,347 ground-truth events of UNSW-NB15. |
| `hasil/N00_data_utama_untuk_R.csv` | Analysis sample (n = 1,439): attack flows, total flows, log exposure, session indicator, and seven standardized lagged non-attack covariates. |
| `pustaka_count.py` | Basic functions: per-minute data preparation, model estimation (NB2, ZINB, hurdle, beta-binomial, session-specific dispersion), prediction, HAC, Vuong, Diebold–Mariano. |
| `pustaka_revisi.py` | Additional functions: lagged covariates, NB-INGARCH, Ljung–Box, automatic HAC bandwidths, DM with the HLN correction, Holm. |
| `00_…ipynb` – `11_…ipynb` | Notebooks (see the map below). |
| `hasil/` | All outputs (CSV tables, figures) as produced by the notebooks. |
| `run_all.py`, `RUN_ALL.bat`, `requirements.txt` | Run everything in one command. |

## Notebooks

| Notebook | Content |
|---|---|
| `00_Extract_Raw_Data` | Builds the per-minute file V20 from the raw NF-UNSW-NB15-v3 file (optional). |
| `01_Data_and_Verification_against_Original` | Sessions, the attack-free period, conversion artifacts, time alignment with the original UNSW-NB15. |
| `02_Main_Tables` | Tables 1–10 of the article. |
| `03_Supplementary_Numbers` | Leave-one-session-out, rolling origin, free offset coefficient, multiple starts, HAC bandwidths, thresholds. |
| `04_Additional_Analyses` | Out-of-sample dynamic models, partially converted minutes, threshold-1 sample, ZINB-WD starts. |
| `05_Simulation` | Simulation of one block of zeros versus dispersed zero inflation (Table 11). |
| `06_Figures` | Figures 1 and 2. |
| `07_Robustness_Same_Minute_Covariates` | Robustness check with same-minute all-flow covariates. |
| `08_Validation_Sample_with_Artifacts` | Validation in the sample that retains the artifact minutes (n = 1,460). |
| `09_Technical_Checks` | Influence (Cook's distance) and technical checks used in the response to the reviewers. |
| `10_R_pscl_Cross_Check` | Cross-check of the main fits with R (pscl). |
| `11_Non_Attack_Exposure` | Free coefficient with non-attack flows as exposure. |

## Map from the article to the notebooks and outputs

| Article | Notebook | Output in `hasil/` |
|---|---|---|
| 2.1 Data: 1,467 minutes, sessions, 625-minute block, seven artifact minutes, time alignment (correlation 0.90), original files end at 12:21 | 01 | `R01`–`R03`, `R05b`, figures `R05_*.png` |
| 2.1 Attack counts, original data vs NetFlow (321,283 vs 127,693; correlations 0.38/0.32) | 03 §7 | `P06` |
| 2.1 29 partially converted minutes; ratios 0.79 vs 0.37 | 04 §2 | `Q02` |
| 2.1 Exclusion rules, n = 1,439 (737/702) | 02 | `N00` |
| 2.2 Starting values: ZINB-W 25/25; ZINB-WD 10 starts | 03 §4; 04 §4 | `P04`; `Q05` |
| 2.2 Cross-check with R/pscl (differences < 10⁻⁶) | 10 | `R13_cek_silang_pscl.csv/.txt` |
| 2.3 Automatic HAC bandwidths (15.3; 12.6) | 03 §4 | `P04` |
| 3.1 Table 1, Cameron–Trivedi | 02 | `N01` |
| Figure 1 | 06 §1 | `G01_deret_waktu_dua_sesi.png/.pdf` |
| 3.2 Tables 2 and 3, Vuong (−0.97; −1.15) | 02 | `N02`, `N03` (Vuong printed in the output) |
| 3.3 Table 4, Ljung–Box | 02 | `N04`, `N05`, `N05b` |
| 3.4 Tables 5, 6, and 7 (chronological, within session) | 02 | `N06`, `N06b`, `N07` |
| 3.4 Rolling origin (p = 0.449); LOSO (594 zeros; MAE > 3×10⁶) | 03 §1–2 | `P01`, `P02` |
| 3.4 Source of the exploding NB2 predictions in LOSO (inbound duration 49 SD) | 04 §5 | `Q06` |
| 3.5 Table 8, dynamic models; ZINB-M (π 1.000/0.009) | 02 | `N10` (π printed in the output) |
| 3.5 Out-of-sample dynamic models (0.071/0.065; INGARCH −0.29/−0.27) | 04 §1 | `Q01`, `Q01b` |
| 3.6 Table 9 (and β₀/α of the 7-covariate model), Table 10 | 02 | `N08`, `N09` |
| 3.6 TTL 206 vs 31; unknown protocol 19% vs 5% | 02 (last cell) | `N12` |
| 3.7 Table 11 | 05 | `R60`, `R61` |
| Figure 2 | 06 §4 | `G04_simulasi_EN.png/.pdf` |
| 3.8 No covariates, thresholds 1/10/20 (n = 1,445; minimum 87 flows) | 03 §5–6; 04 §3 | `P05`; `Q04` |
| 3.8 Without the 29 partially converted minutes (n = 1,410) | 04 §2 | `Q03`, `Q03b` |
| 3.8 Same-minute covariates without artifacts (0.010/0.007; Holm 0.006/0.048) | 07 | `R72` |
| 3.8 Sample with artifacts, n = 1,460 (0.03–0.06; p = 0.041) | 08 | `R41` |
| 3.8 Three of the four most influential minutes (Cook) | 09 §8 | `R16` |
| 3.8 Free coefficient on log T 1.22 (SE 0.088); E[Y] ≤ T | 03 §3 | `P03` |
| 3.8 Non-attack exposure: free coefficient 1.06 (SE 0.093), same AIC ranking | 11 | `P11` |

Output file names follow the working order of the analysis, so the table number in a file name (for example `N08_tabel8_…`) does not always match the table number in the final article; the map above is authoritative.

Some markdown cells in the notebooks are working notes from the revision (marked "Working note" or "Draft sentence"); section and table numbers in those notes may refer to earlier drafts. Notebook 09, apart from Section 8, contains background material for the response to the reviewers and uses the specification of the original manuscript.

## Glossary of Indonesian names

Code identifiers, output file names, column names, and some printed labels are in Indonesian. The most frequent terms:

| Indonesian | English | Indonesian | English |
|---|---|---|---|
| `hasil` | results | `data_asli` | original data |
| `pustaka` | library | `naskah` | manuscript |
| `tabel` | table | `kecocokan` | fit |
| `nol`, `nol_harapan` | zero(s), expected zeros | `nol_teramati` | observed zeros |
| `sesi` | session | `blok`, `blok_feb` | block; session-2 indicator (W) |
| `serangan`, `nonserangan` | attack, non-attack | `menit` | minute |
| `skor_log` | logarithmic score | `luar_sampel` | out of sample |
| `latih`, `uji` | training, test | `ambang` | threshold |
| `kovariat` | covariate | `koefisien` | coefficient |
| `simulasi` | simulation | `ringkasan` | summary |
| `per_replikasi` | per replicate | `skenario` | scenario |
| `rezim` | regime | `ledakan` | explosion (exploding predictions) |
| `penyelarasan_waktu` | time alignment | `dikeluarkan` | excluded |
| `konversi_parsial` | partial conversion | `ketahanan` | robustness |
| `sumber` | source | `deret_waktu` | time series |
| `cek_silang` | cross-check | `berhasil`, `gagal` | succeeded, failed |
| `Januari` (Jan) / `Februari` (Feb) | session 1 / session 2 | `rata2` | mean |

## Source data and licenses

The data in this package are derived aggregates of two public datasets, which are not redistributed here:

- NF-UNSW-NB15-v3: M. Luay et al., The University of Queensland, 2025, doi:10.48610/6e0eda1; described in M. Luay et al., IEEE Access, vol. 14, pp. 66899–66913, 2026, doi:10.1109/ACCESS.2026.3688204.
- UNSW-NB15: N. Moustafa and J. Slay, UNSW Canberra, 2015, doi:10.1109/MilCIS.2015.7348942.

The raw files are not included because of their size; they are available from their official sources. To use them, place them in
`../Data_Set/NF-UNSW-NB15-v3/data/` and `../Data_Set/UNSW-NB15-asli/` (relative to this folder) and run notebooks 00 and 01.

Users of the derived data must also respect the terms of use of these source datasets and cite them.
The code is released under the MIT License, and the derived data under CC BY-NC-SA 4.0 (see `LICENSE.txt`).

## Citation

Please cite the article and this record (see `CITATION.cff`):

M. R. Wujudi, N. A. Purnami, and M. A. Alwansyah, “Data and code for: Comparative Analysis of Static Count Regression Models for Attack Flow Counts in the NF-UNSW-NB15-v3 Dataset,” Zenodo, 2026, doi: 10.5281/zenodo.24672647.
