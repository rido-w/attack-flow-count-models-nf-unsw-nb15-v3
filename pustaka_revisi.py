"""
pustaka_revisi.py -- fungsi tambahan untuk analisis naskah revisi (folder reproduksi) (tanggapan reviewer CAKRAWALA, November 2026).

File ini TIDAK menggandakan pustaka_count.py. Semua fungsi lama (siapkan_data, fit_nb, fit_zinbw, fit_nbd,
fit_bb, pred, hac_se, diebold_mariano, ...) di-import dari pustaka_count.py di folder ini, sehingga data dan
spesifikasi model identik dengan naskah. Yang ditambahkan di sini:

  1. Lokasi folder & pembacaan data
  2. Kovariat lag dan respons lag (per sesi, tanpa melintasi celah waktu)
  3. NB-INGARCH(1,1) log-linear dengan offset (MLE sendiri, rekursi di-reset tiap sesi)
  4. Diagnostik: residual Pearson, Ljung-Box, bandwidth HAC otomatis (Andrews 1991; Newey-West 1994)
  5. Uji Diebold-Mariano dengan koreksi Harvey-Leybourne-Newbold, koreksi uji berganda (Holm, BH)
  6. Fungsi multi-start yang melaporkan semua titik awal (untuk komentar reviewer #10)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln, expit

# ---------------------------------------------------------------------------
# 1. Lokasi folder
# ---------------------------------------------------------------------------
DIR_INI = Path(__file__).resolve().parent
DIR_04G = DIR_INI                      # pustaka_count.py ada di folder yang sama
DIR_HASIL = DIR_INI / "hasil"
DIR_HASIL.mkdir(exist_ok=True)
if str(DIR_04G) not in sys.path:
    sys.path.insert(0, str(DIR_04G))

from pustaka_count import *          # noqa: E402,F401,F403  (semua fungsi & konstanta naskah)
import pustaka_count as pc           # noqa: E402

FILE_V20_PENUH = DIR_INI / "data" / "V20_fitur_per_menit_per_label.csv"
DIR_CACHE = DIR_INI / "data" / "cache_data_asli"   # agregasi per menit data asli UNSW-NB15 (notebook 01)


def muat_data():
    """(v20, data utama n = 1.460, data kovariat non-serangan)."""
    v20 = pc.baca_v20(FILE_V20_PENUH)
    return v20, pc.siapkan_data(v20), pc.siapkan_data_nonserangan(v20)


def simpan(df, nama):
    p = DIR_HASIL / nama
    df.to_csv(p, index=False)
    print("disimpan:", p.name)
    return df


# ---------------------------------------------------------------------------
# 2. Lag
# ---------------------------------------------------------------------------
def tambah_lag(d, kolom, maks_celah_menit=1, akhiran="_lag1"):
    """Tambah kolom lag-1 untuk `kolom`. Lag dihitung di dalam sesi; bila menit sebelumnya tidak ada
    (awal sesi, atau ada menit yang dikeluarkan karena T < ambang sehingga celah > maks_celah_menit), lag = NaN.
    Juga menambah 'log1p_y_lag1' = log(1 + y_{t-1}) dan 'share_lag1' = y_{t-1}/T_{t-1}."""
    d = d.sort_values("flow_start_dt").reset_index(drop=True).copy()
    celah = d.flow_start_dt.diff().dt.total_seconds().div(60)
    sesi_baru = d[pc.W].diff().fillna(1) != 0
    valid = (~sesi_baru) & (celah <= maks_celah_menit)
    for k in kolom:
        d[k + akhiran] = d[k].shift(1).where(valid)
    d["log1p_y_lag1"] = np.log1p(d.attack_count.shift(1)).where(valid)
    d["share_lag1"] = (d.attack_count.shift(1) / d.total_flows.shift(1)).where(valid)
    d["lag_valid"] = valid
    return d


def standardisasi(d, kolom, acuan=None):
    """z-score kolom (rata-rata/SD dari `acuan`, default d sendiri). Menulis kolom + '_z'."""
    acuan = d if acuan is None else acuan
    d = d.copy()
    for k in kolom:
        d[k + "_z"] = (d[k] - acuan[k].mean()) / acuan[k].std()
    return d


# ---------------------------------------------------------------------------
# 3. NB-INGARCH(1,1) log-linear dengan offset
#    eta_t = log T_t + x_t'b + a1*log(1+y_{t-1}) + b1*(eta_{t-1} - log T_{t-1}),  y_t | F_{t-1} ~ NB2(mu_t = exp(eta_t), alpha_s)
#    Rekursi di-reset pada awal tiap sesi dan setelah celah waktu (eta_{t-1} diganti x_t'b).
#    Ini setara dengan model log-linear Fokianos & Tjostheim (2011) yang dipakai paket R tscount (link = "log").
# ---------------------------------------------------------------------------
def _ingarch_eta(th, X, off, ylag, reset):
    """eta_t = off_t + lin_t;  lin_t = x_t'b + a1*ylag_t + b1*lin_{t-1}, dengan lin_t = x_t'b pada titik reset.
    Rekursi linear dihitung per segmen dengan scipy.signal.lfilter (cepat)."""
    from scipy.signal import lfilter
    k = X.shape[1]
    b, a1, b1 = th[:k], th[k], th[k + 1]
    c = X @ b + a1 * ylag * (~reset)
    lin = np.empty_like(c)
    idx = np.r_[np.flatnonzero(reset), len(c)]
    for s0, s1 in zip(idx[:-1], idx[1:]):
        lin[s0:s1] = lfilter([1.0], [1.0, -b1], c[s0:s1])
    return off + lin


def _ingarch_desain(d, cols, disp_per_sesi, zi):
    d = d.sort_values("flow_start_dt").reset_index(drop=True)
    y = d.attack_count.values.astype(float); off = d.log_total_flows.values
    X = pc.X_of(d, cols).values
    celah = d.flow_start_dt.diff().dt.total_seconds().div(60).fillna(999).values
    sesi_baru = np.r_[True, np.diff(d[pc.W].values) != 0]
    reset = sesi_baru | (celah > 1)
    ylag = np.r_[0.0, np.log1p(y[:-1])]
    Z = pc.X_of(d, [pc.W]).values if disp_per_sesi else np.ones((len(y), 1))
    Zi = pc.X_of(d, [pc.W]).values if zi else None
    return d, y, off, X, reset, ylag, Z, Zi


def ingarch_logobs(th, d, cols, disp_per_sesi=True, zi=False):
    """Log-peluang per observasi (bersyarat masa lalu) untuk parameter th pada data d (urut waktu).
    Dipakai juga untuk prediksi satu langkah ke depan: fit pada data latih, evaluasi pada data penuh, ambil baris uji."""
    d, y, off, X, reset, ylag, Z, Zi = _ingarch_desain(d, cols, disp_per_sesi, zi)
    k = X.shape[1]; kz = Z.shape[1]
    eta = _ingarch_eta(th, X, off, ylag, reset)
    mu = np.exp(np.clip(eta, -50, 50))
    a = np.exp(np.clip(Z @ th[k + 2:k + 2 + kz], -30, 30)); r = 1 / a; lmr = np.log(r + mu)
    l = gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * (np.log(r) - lmr) + y * (np.log(mu) - lmr)
    pi = None
    if Zi is not None:
        pi = np.clip(expit(Zi @ th[k + 2 + kz:]), 1e-12, 1 - 1e-12); l0 = r * (np.log(r) - lmr)
        l = np.where(y == 0, np.log(pi + (1 - pi) * np.exp(l0)), np.log(1 - pi) + l)
    return l, mu, pi, a, d


def fit_ingarch(d, cols, disp_per_sesi=True, zi=False, starts=None):
    """NB-INGARCH(1,1) log-linear. cols = kovariat bagian rata-rata (biasanya [W] atau X7+[W]).
    disp_per_sesi: log(alpha) = d0 + d1*W.  zi=True: tambah komponen nol logit(pi) = g0 + g1*W.
    Urutan parameter: [b (konstanta, cols...), a1, b1, d0, (d1), (g0, g1)].
    Mengembalikan dict (x, llf, k, AIC, BIC, llo, mu, pi, a, d)."""
    d = d.sort_values("flow_start_dt").reset_index(drop=True)
    y = d.attack_count.values.astype(float)
    k = len(cols) + 1; kz = 2 if disp_per_sesi else 1

    def nll(th):
        th = np.asarray(th)
        if abs(th[k + 1]) >= 0.999:      # stasioneritas
            return 1e12
        v = -ingarch_logobs(th, d, cols, disp_per_sesi, zi)[0].sum()
        return v if np.isfinite(v) else 1e12

    if disp_per_sesi:
        base = pc.fit_nbd(d, cols)                      # NB2-WD: titik awal a1 = b1 = 0 (model statis tersarang)
        b0 = base["x"][:k]; dd = base["x"][k:k + 2]
    else:
        base = pc.fit_nb(d, cols); b0 = base.params.values[:-1]; dd = np.array([np.log(base.params.values[-1])])
    if starts is None:
        starts = [(0.0, 0.0), (0.3, 0.3), (0.6, 0.2), (0.1, 0.7), (0.3, 0.6)]
    best = None
    for a1, b1 in starts:
        bb = b0 * (1 - b1); bb[0] = b0[0] * (1 - b1) - a1 * np.log1p(np.mean(y))
        s0 = np.r_[bb, a1, b1, dd]
        cands = [s0] if not zi else [np.r_[s0, -3.0, 0.0], np.r_[s0, 1.7, -6.0]]
        for c0 in cands:
            r0 = minimize(nll, c0, method="BFGS", options=dict(maxiter=5000))
            r1 = minimize(nll, r0.x, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000, xatol=1e-8, fatol=1e-8))
            r2 = minimize(nll, r1.x, method="BFGS", options=dict(maxiter=5000))
            r = min([r0, r1, r2], key=lambda q: q.fun)
            if best is None or r.fun < best.fun:
                best = r
    l, mu, pi, a, d = ingarch_logobs(best.x, d, cols, disp_per_sesi, zi)
    npar = len(best.x)
    return dict(x=best.x, llf=l.sum(), k=npar, AIC=-2 * l.sum() + 2 * npar, BIC=-2 * l.sum() + npar * np.log(len(y)),
                llo=l, mu=mu, pi=pi, a=a, cols=list(cols), zi=zi, disp_per_sesi=disp_per_sesi, d=d)


def p0_ingarch(m):
    """Peluang nol per observasi dari hasil fit_ingarch (bersyarat masa lalu)."""
    r = 1 / m["a"]
    p0 = np.exp(r * (np.log(r) - np.log(r + m["mu"])))
    return p0 if m["pi"] is None else m["pi"] + (1 - m["pi"]) * p0


# ---------------------------------------------------------------------------
# 4. Diagnostik
# ---------------------------------------------------------------------------
def resid_pearson_nb(y, mu, a, pi=None):
    """Residual Pearson untuk NB2 atau ZINB (pi = peluang nol struktural)."""
    if pi is None:
        return (y - mu) / np.sqrt(mu + a * mu ** 2)
    m = (1 - pi) * mu
    v = (1 - pi) * mu * (1 + mu * (a + pi))
    return (y - m) / np.sqrt(v)


def ljung_box(e, lags=(20,), putus=None):
    """Ljung-Box. putus = label sesi -> juga dihitung per sesi. Mengembalikan dict."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    e = np.asarray(e)
    out = {"keseluruhan": acorr_ljungbox(e, lags=list(lags)).lb_stat.iloc[-1]}
    if putus is not None:
        for s in np.unique(putus):
            out[f"sesi {int(s)}"] = acorr_ljungbox(e[putus == s], lags=list(lags)).lb_stat.iloc[-1]
    return out


def bandwidth_andrews(S):
    """Bandwidth Bartlett otomatis Andrews (1991) dengan aproksimasi AR(1) per kolom skor S (n x p)."""
    S = np.asarray(S); n = S.shape[0]
    num = den = 0.0
    for j in range(S.shape[1]):
        s = S[:, j] - S[:, j].mean()
        if s.std() == 0:
            continue
        rho = np.clip((s[1:] @ s[:-1]) / (s[:-1] @ s[:-1]), -0.97, 0.97)
        sig2 = (s[1:] - rho * s[:-1]).var()
        num += 4 * rho ** 2 * sig2 ** 2 / ((1 - rho) ** 6 * (1 + rho) ** 2)
        den += sig2 ** 2 / (1 - rho) ** 4
    alpha1 = num / den
    return 1.1447 * (alpha1 * n) ** (1 / 3)


def bandwidth_nw94(S, w=None):
    """Bandwidth Bartlett Newey-West (1994), plug-in nonparametrik dengan n_pilot = 4(n/100)^(2/9)."""
    S = np.asarray(S); n = S.shape[0]
    w = np.ones(S.shape[1]) if w is None else np.asarray(w)
    f = (S - S.mean(0)) @ w
    m = int(np.floor(4 * (n / 100) ** (2 / 9)))
    g = np.array([(f[j:] @ f[:n - j]) / n for j in range(m + 1)])
    s0 = g[0] + 2 * g[1:].sum()
    s1 = 2 * (np.arange(1, m + 1) * g[1:]).sum()
    gamma = 1.1447 * ((s1 / s0) ** 2) ** (1 / 3)
    return gamma * n ** (1 / 3), m


def aturan_jempol_nw(n):
    """Aturan praktis Newey-West: floor(4 (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


# ---------------------------------------------------------------------------
# 5. Diebold-Mariano lanjutan
# ---------------------------------------------------------------------------
def dm_lengkap(dl, L=20, h=1):
    """DM untuk selisih skor log per observasi dl (positif = model pertama lebih baik).
    Mengembalikan dict: rata-rata selisih, DM (NW L), p normal, DM-HLN (koreksi Harvey-Leybourne-Newbold 1997,
    acuan t_{n-1}), p HLN."""
    dl = np.asarray(dl); n = len(dl)
    s, p = pc.diebold_mariano(dl, L)
    kor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    s_hln = s * kor
    p_hln = 2 * stats.t.sf(abs(s_hln), n - 1)
    return dict(selisih=dl.mean(), DM=s, p=p, DM_HLN=s_hln, p_HLN=p_hln, n=n, L=L)


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def bh(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)[::-1]
    adj = np.empty(m); run = 1.0
    for i, j in enumerate(o):
        run = min(run, p[j] * m / (m - i)); adj[j] = run
    return adj


# ---------------------------------------------------------------------------
# 6. Multi-start dengan laporan semua titik awal (komentar #10)
# ---------------------------------------------------------------------------
def multistart_zinbw(d, cols, n_acak=20, seed=2026):
    """Fit ZINB-W (statsmodels, p=2) dari titik awal deterministik + n_acak titik awal acak.
    Mengembalikan DataFrame: titik awal, metode, log-likelihood akhir, norma gradien, konvergen."""
    from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP
    rng = np.random.default_rng(seed)
    cc = list(cols) + [pc.W]
    y = d.attack_count.values; X = pc.X_of(d, cc); Xi = pc.X_of(d, [pc.W])
    m = ZeroInflatedNegativeBinomialP(y, X, exog_infl=Xi, offset=d.log_total_flows.values, p=2)
    ref = pc.fit_nb(d, cc); cs = np.r_[ref.params.values[:-1], max(ref.params.values[-1], 1e-3)]
    awal = [("deterministik", np.r_[g0, 0.0, cs]) for g0 in (0.0, -0.3, 0.3, 2.0, -3.0)]
    for i in range(n_acak):
        g = rng.normal(0, 2, 2)
        b = cs[:-1] + rng.normal(0, 0.5, len(cs) - 1)
        a = np.exp(rng.normal(np.log(cs[-1]), 1.0))
        awal.append((f"acak {i + 1}", np.r_[g, b, a]))
    baris, terbaik = [], None
    for nama, s in awal:
        try:
            r1 = m.fit(start_params=s, method="nm", maxiter=40000, disp=0)
            r2 = m.fit(start_params=r1.params.values, method="bfgs", maxiter=5000, disp=0)
            r = r2 if (np.isfinite(r2.llf) and r2.llf >= r1.llf) else r1
            g = np.linalg.norm(m.score(r.params.values))
            baris.append(dict(titik_awal=nama, llf=r.llf, norma_gradien=g, konvergen=bool(r.mle_retvals.get("converged", False))))
            if np.isfinite(r.llf) and (terbaik is None or r.llf > terbaik.llf):
                terbaik = r
        except Exception as e:
            baris.append(dict(titik_awal=nama, llf=np.nan, norma_gradien=np.nan, konvergen=False))
    return pd.DataFrame(baris), terbaik
