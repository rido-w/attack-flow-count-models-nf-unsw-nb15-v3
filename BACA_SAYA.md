# Reproduksi Naskah CAKRAWALA (Revisi R1)

Folder ini berisi semua notebook yang menghasilkan **setiap tabel, gambar, dan angka** di naskah revisi
*Comparative Analysis of Static Count Regression Models for Attack Flow Counts in the NF-UNSW-NB15-v3 Dataset*
(`Manuscript_CAKRAWALA_Wujudi_et_al_EN_R1m.docx`). Folder ini berdiri sendiri: data dan pustaka yang diperlukan sudah ada di dalamnya.

Arsip publik: Zenodo, doi:10.5281/zenodo.24672647 (lisensi kode MIT; data turunan CC BY-NC-SA 4.0).

## Cara menjalankan

1. Pasang paket: `pip install -r requirements.txt` (versi acuan: Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2).
2. Klik dua kali `JALANKAN_SEMUA.bat` (Windows), atau dari terminal di folder ini: `python jalankan_semua.py`.
   Skrip mengecek lingkungan, lalu menjalankan notebook 01–09 berurutan di kernel baru dan menyimpan outputnya. Ringkasan ada di `hasil/LOG_jalan_semua.csv`.
3. Notebook 10 (cek silang dengan R) dijalankan terpisah dengan kernel R (IRkernel) setelah notebook 02. Paket R: `pscl`.
4. Notebook 00 hanya perlu bila ingin membangun ulang `data/V20...` dari file mentah `NF-UNSW-NB15-v3.csv`.

Tutup tab notebook di Jupyter/VS Code sebelum menjalankan skrip, supaya output baru tidak tertimpa versi yang masih terbuka.
Waktu jalan di lingkungan uji ±35 menit; di laptop bisa 2–3 kali lebih lama.

## Isi folder

| File / folder | Isi |
|---|---|
| `pustaka_count.py` | Fungsi dasar: penyusunan data per menit, estimasi model (NB2, ZINB, hurdle, beta-binomial, dispersi per sesi), prediksi, HAC, Vuong, Diebold–Mariano |
| `pustaka_revisi.py` | Fungsi tambahan: kovariat lag, NB-INGARCH, Ljung–Box, bandwidth HAC otomatis, DM dengan koreksi HLN, Holm |
| `data/V20_fitur_per_menit_per_label.csv` | Agregasi per menit dan per label dari NF-UNSW-NB15-v3 (input utama semua notebook) |
| `data/cache_data_asli/` | Agregasi per menit dari file asli UNSW-NB15 dan ground truth (`R04`, `R05`, `R05c`), dipakai bila file mentah tidak ada |
| `00`–`11` | Notebook (lihat peta di bawah) |
| `hasil/` | Semua output (CSV, PNG, PDF) |
| `jalankan_semua.py`, `JALANKAN_SEMUA.bat`, `requirements.txt` | Menjalankan ulang semuanya |

## Peta naskah → notebook → file hasil

| Bagian naskah | Notebook | File di `hasil/` |
|---|---|---|
| 2.1 Data: 1.467 menit, sesi, blok 625 menit, tujuh menit artefak, penyelarasan waktu (korelasi 0,90), file asli berakhir 12:21 | 01 | `R01`–`R03`, `R05b`, gambar `R05_*.png` |
| 2.1 Jumlah serangan data asli vs NetFlow (321.283 vs 127.693; korelasi 0,38/0,32) | 03 §7 | `P06` |
| 2.1 29 menit dengan konversi parsial; rasio 0,79 vs 0,37 | 04 §2 | `Q02` |
| 2.1 Aturan eksklusi, n = 1.439 (737/702) | 02 | `N00` |
| 2.2 Titik awal: ZINB-W 25/25; ZINB-WD 10 titik awal | 03 §4; 04 §4 | `P04`; `Q05` |
| 2.2 Cek silang R/pscl (selisih < 10⁻⁶) | 10 | `R13_cek_silang_pscl.csv/.txt` |
| 2.3 Bandwidth HAC otomatis (15,3; 12,6) | 03 §4 | `P04` |
| 3.1 Tabel 1, Cameron–Trivedi | 02 | `N01` |
| Gambar 1 | 06 §1 | `G01_deret_waktu_dua_sesi.png/.pdf` |
| 3.2 Tabel 2, Tabel 3, Vuong (−0,97; −1,15) | 02 | `N02`, `N03` (Vuong dicetak di output) |
| 3.3 Tabel 4, Ljung–Box | 02 | `N04`, `N05`, `N05b` |
| 3.4 Tabel 5, 6, 7 (kronologis, per sesi) | 02 | `N06`, `N06b`, `N07` |
| 3.4 Rolling origin (p = 0,449); LOSO (594 nol; MAE > 3×10⁶) | 03 §1–2 | `P01`, `P02` |
| 3.4 Sumber ledakan NB2 pada LOSO (durasi inbound 49 SD) | 04 §5 | `Q06` |
| 3.5 Tabel 8 model dinamis; ZINB-M (π 1,000/0,009) | 02 | `N10` (π dicetak di output) |
| 3.5 Luar sampel model dinamis (0,071/0,065; INGARCH −0,29/−0,27) | 04 §1 | `Q01`, `Q01b` |
| 3.6 Tabel 9 (dan β₀/α model 7 kovariat), Tabel 10 | 02 | `N08`, `N09` |
| 3.6 TTL 206 vs 31; protokol tak dikenal 19% vs 5% | 02 (sel terakhir) | `N12` |
| 3.7 Tabel 11 | 05 | `R60`, `R61` |
| Gambar 2 | 06 §4 | `G04_simulasi_EN.png/.pdf` |
| 3.8 Tanpa kovariat, ambang 1/10/20 (n = 1.445; min 87 flow) | 03 §5–6; 04 §3 | `P05`; `Q04` |
| 3.8 Tanpa 29 menit konversi parsial (n = 1.410) | 04 §2 | `Q03`, `Q03b` |
| 3.8 Kovariat menit yang sama tanpa artefak (0,010/0,007; Holm 0,006/0,048) | 07 | `R72` |
| 3.8 Sampel dengan artefak n = 1.460 (0,03–0,06; p = 0,041) | 08 | `R41` |
| 3.8 Tiga dari empat menit paling berpengaruh (Cook) | 09 §8 | `R16` |
| 3.8 Koefisien log T bebas 1,22 (SE 0,088); E[Y] ≤ T | 03 §3 | `P03` |
| 3.8 Eksposur flow non-serangan: koefisien bebas 1,06 (SE 0,093), urutan AIC sama | 11 | `P11` |

Beberapa sel markdown di notebook adalah catatan kerja selama revisi (misalnya "Kalimat untuk naskah", yaitu draf kalimat). Nomor bagian dan tabel di dalam catatan itu bisa merujuk ke draf sebelumnya; gunakan peta di atas sebagai acuan.

Notebook 09 juga memuat bahan surat tanggapan (komentar #10–#12, #15, #24–#27, #29) pada spesifikasi naskah awal; bagian itu tidak dirujuk naskah revisi.

## Sumber data

- NF-UNSW-NB15-v3: M. Luay dkk., The University of Queensland, 2025, doi:10.48610/6e0eda1.
- UNSW-NB15 asli dan ground truth: N. Moustafa dan J. Slay, UNSW Canberra (halaman resmi UNSW-NB15).

File mentah tidak disertakan karena besar dan tersedia di sumber resminya. Untuk memakainya, taruh di `../Data_Set/NF-UNSW-NB15-v3/data/` dan `../Data_Set/UNSW-NB15-asli/` (relatif terhadap folder ini), lalu jalankan notebook 00 dan 01.
