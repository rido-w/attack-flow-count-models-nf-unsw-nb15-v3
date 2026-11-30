"""
pustaka_count.py -- shared functions for the reproduction notebooks of the article
"Comparative Analysis of Static Count Regression Models for Attack Flow Counts in the NF-UNSW-NB15-v3 Dataset".
(File, function, and column names are in Indonesian; see the glossary in README.md.)

All notebooks import this file, so the data, model specifications, and estimation methods are
identical across all analyses. Contents:

  1. Constants and variable names
  2. Data preparation (from V20_fitur_per_menit_per_label.csv)
  3. Model estimation: Poisson, NB2, ZIP, ZINB, ZINB-W, Hurdle NB, NB2-WD/ZINB-WD, beta-binomial
  4. Inference: HAC (Newey-West) SE, Vuong test (HAC variance), Diebold-Mariano
  5. Prediction: predictive log-probabilities, zero probabilities, expected values
"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson
from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln, expit, betaln

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Constants
# ---------------------------------------------------------------------------
FILE_V20 = "data/V20_fitur_per_menit_per_label.csv"
AMBANG = 5                 # minutes with fewer than 5 total flows are excluded
BATAS_SESI = "2015-02-01"  # boundary between session 1 (January) and session 2 (February)
L_HAC = 20                 # main Newey-West lag

FIT_RAW = ["DURATION_IN", "IN_BYTES", "OUT_BYTES", "SRC_TO_DST_IAT_STDDEV", "DST_TO_SRC_IAT_STDDEV", "MIN_TTL"]
FITUR = [f + "_avg" for f in FIT_RAW] + ["L7_PROTO_unknown_share"]
X7 = [f + "_z" for f in FITUR]     # 7 standardized covariates
W = "blok_feb"                     # session indicator (0 = January / session 1, 1 = February / session 2)

NAMA = {"DURATION_IN_avg_z": "Durasi inbound", "IN_BYTES_avg_z": "Byte inbound", "OUT_BYTES_avg_z": "Byte outbound",
        "SRC_TO_DST_IAT_STDDEV_avg_z": "SD IAT maju", "DST_TO_SRC_IAT_STDDEV_avg_z": "SD IAT mundur",
        "MIN_TTL_avg_z": "TTL minimum", "L7_PROTO_unknown_share_z": "Proporsi protokol L7 tak dikenal",
        "IAT_gabungan_z": "SD IAT (gabungan)", "blok_feb": "Sesi Februari (W)", "const": "Intersep (count)",
        "inflate_const": "Intersep (zero-inflation)", "inflate_blok_feb": "Sesi Februari (zero-inflation)",
        "alpha": "Dispersi (alpha)", "log_total_flows": "log(T) sebagai kovariat"}


# ---------------------------------------------------------------------------
# 2. Data preparation
# ---------------------------------------------------------------------------
def baca_v20(path=FILE_V20):
    return pd.read_csv(path, parse_dates=["flow_start_dt"])


def _agregasi(v, lebar_menit=1, label=None):
    """Sum V20 per time window. label=None -> all flows; 0 -> non-attack flows only."""
    v = v.copy()
    v["jendela"] = v.flow_start_dt.dt.floor(f"{lebar_menit}min")
    v["n_serangan"] = np.where(v.Label == 1, v.n_flow, 0)
    kol = [f"sum_{f}" for f in FIT_RAW] + [f"n_{f}" for f in FIT_RAW] + ["n_flow", "n_l7_unknown", "n_serangan"]
    semua = v.groupby("jendela")[kol].sum()
    fitur_dari = semua if label is None else v[v.Label == label].groupby("jendela")[kol].sum().reindex(semua.index)
    d = pd.DataFrame({"attack_count": semua.n_serangan.astype(int), "total_flows": semua.n_flow.astype(int)}, index=semua.index)
    for f in FIT_RAW:
        d[f + "_avg"] = fitur_dari[f"sum_{f}"] / fitur_dari[f"n_{f}"]
    d["L7_PROTO_unknown_share"] = fitur_dari.n_l7_unknown / fitur_dari.n_flow
    d["n_flow_sumber_kovariat"] = fitur_dari.n_flow
    d.index.name = "flow_start_dt"
    return d.reset_index()


def _lengkapi(d):
    d = d.sort_values("flow_start_dt").reset_index(drop=True)
    d["IAT_gabungan"] = (d.SRC_TO_DST_IAT_STDDEV_avg + d.DST_TO_SRC_IAT_STDDEV_avg) / 2
    for f in FITUR + ["IAT_gabungan"]:
        d[f + "_z"] = (d[f] - d[f].mean()) / d[f].std()
    d["log_total_flows"] = np.log(d.total_flows)
    d[W] = (d.flow_start_dt >= BATAS_SESI).astype(float)
    return d


def siapkan_data(v20, ambang=AMBANG, lebar_menit=1):
    """Main data: covariates = means over all flows; minutes with total flows < threshold are excluded."""
    d = _agregasi(v20, lebar_menit)
    d = d[d.total_flows >= ambang]
    return _lengkapi(d)


def siapkan_data_nonserangan(v20, ambang=AMBANG):
    """Covariates computed from non-attack flows only. Response and offset as in the main data.
    A minute is excluded if total flows < threshold OR non-attack flows < threshold."""
    d = _agregasi(v20, 1, label=0)
    d = d[(d.total_flows >= ambang) & (d.n_flow_sumber_kovariat >= ambang) & d[FITUR].notna().all(axis=1)]
    return _lengkapi(d)


# ---------------------------------------------------------------------------
# 3. Model estimation
# ---------------------------------------------------------------------------
def X_of(d, cols):
    return sm.add_constant(d[list(cols)], has_constant="add")


def fit_poisson(d, cols):
    try:
        r = sm.GLM(d.attack_count.values, X_of(d, cols), family=sm.families.Poisson(), offset=d.log_total_flows.values).fit()
        if np.isfinite(r.llf):
            return r
    except Exception:
        pass
    # fallback if IRLS diverges
    m = sm.Poisson(d.attack_count.values, X_of(d, cols), offset=d.log_total_flows.values)
    st = np.r_[np.log(d.attack_count.sum() / d.total_flows.sum() + 1e-6), np.zeros(len(cols))]
    r1 = m.fit(start_params=st, method="nm", maxiter=20000, disp=0)
    return m.fit(start_params=r1.params.values, method="bfgs", maxiter=5000, disp=0)


def fit_nb(d, cols):
    """NB2 with offset. Several methods and starting values; the highest finite log-likelihood is kept."""
    y = d.attack_count.values; X = X_of(d, cols); off = d.log_total_flows.values
    m = sm.NegativeBinomial(y, X, offset=off)
    kand = []
    for metode in ["newton", "bfgs", "nm"]:
        try:
            r = m.fit(method=metode, maxiter=5000, disp=0)
            if np.isfinite(r.llf):
                kand.append(r)
                break
        except Exception:
            pass
    pp = np.asarray(fit_poisson(d, cols).params)
    for a0 in [0.5, 2.0, 5.0]:
        for metode in ["nm", "bfgs", "newton"]:
            try:
                st = np.r_[pp, a0] if metode != "bfgs" or not kand else kand[-1].params.values
                r = m.fit(start_params=st, method=metode, maxiter=20000 if metode == "nm" else 5000, disp=0)
                if metode == "nm":
                    r = m.fit(start_params=r.params.values, method="newton", maxiter=200, disp=0)
                kand.append(r)
            except Exception:
                pass
    kand = [r for r in kand if r is not None and np.isfinite(r.llf) and np.all(np.isfinite(r.params.values))]
    return max(kand, key=lambda r: r.llf)


def fit_zi(d, cols, infl_cols=(), dist="nb", starts=(0.0, -0.3, 0.3), start_params=None):
    """ZINB (dist='nb') or ZIP (dist='poisson'). Multiple starts because the likelihood has local optima.
    infl_cols: covariates of the zero component (empty = intercept only)."""
    y = d.attack_count.values; X = X_of(d, cols)
    Xi = X_of(d, list(infl_cols)) if infl_cols else pd.DataFrame({"const": np.ones(len(d))})
    if dist == "nb":
        m = ZeroInflatedNegativeBinomialP(y, X, exog_infl=Xi, offset=d.log_total_flows.values, p=2)
        ref = fit_nb(d, cols); count_start = np.r_[ref.params.values[:-1], max(ref.params.values[-1], 1e-3)]
    else:
        m = ZeroInflatedPoisson(y, X, exog_infl=Xi, offset=d.log_total_flows.values)
        count_start = fit_poisson(d, cols).params.values
    awal = [np.r_[g0, np.zeros(Xi.shape[1] - 1), count_start] for g0 in starts]
    if start_params is not None:
        awal.append(np.asarray(start_params))
    best = None
    for s in awal:
        try:
            r1 = m.fit(start_params=s, method="nm", maxiter=40000, disp=0)
            r2 = m.fit(start_params=r1.params.values, method="bfgs", maxiter=5000, disp=0)
            r = r2 if (np.isfinite(r2.llf) and r2.llf >= r1.llf) else r1
            if np.isfinite(r.llf) and (best is None or r.llf > best.llf):
                best = r
        except Exception:
            pass
    return best


def fit_zinbw(d, cols):
    """ZINB-W: W in the count part and in the zero component."""
    return fit_zi(d, list(cols) + [W], [W], starts=(0.0, -0.3, 0.3, 2.0, -3.0))


def fit_hurdle(d, cols, infl_cols=()):
    """Hurdle NB: logit (0 vs >0) + zero-truncated NB for y > 0. Returns a dict."""
    y = d.attack_count.values; pos = y > 0
    Xz = X_of(d, list(infl_cols)) if infl_cols else pd.DataFrame({"const": np.ones(len(d))})
    rz = sm.Logit(pos.astype(float), Xz).fit(disp=0)
    m = TruncatedLFNegativeBinomialP(y[pos], X_of(d, cols)[pos], offset=d.log_total_flows.values[pos], p=2)
    ref = fit_nb(d[pos].reset_index(drop=True), cols)
    rc = m.fit(start_params=np.r_[ref.params.values[:-1], max(ref.params.values[-1], 1e-3)], method="bfgs", maxiter=5000, disp=0)
    llo = rz.model.loglikeobs(rz.params.values).copy()
    llo[pos] += rc.model.loglikeobs(rc.params.values)
    k = len(rz.params) + len(rc.params); llf = llo.sum()
    return dict(llf=llf, k=k, AIC=-2 * llf + 2 * k, BIC=-2 * llf + k * np.log(len(y)), llo=llo, rz=rz, rc=rc,
                cols=list(cols), infl=list(infl_cols))


def _nbd_logobs(th, y, X, off, Z, Xi):
    k = X.shape[1]; kz = Z.shape[1]
    mu = np.exp(np.clip(X @ th[:k] + off, -50, 50)); a = np.exp(np.clip(Z @ th[k:k + kz], -30, 30)); r = 1.0 / a
    lmr = np.log(r + mu)
    l = gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * (np.log(r) - lmr) + y * (np.log(mu) - lmr)
    if Xi is not None:
        pi = np.clip(expit(Xi @ th[k + kz:]), 1e-12, 1 - 1e-12); l0 = r * (np.log(r) - lmr)
        l = np.where(y == 0, np.log(pi + (1 - pi) * np.exp(l0)), np.log(1 - pi) + l)
    return l


def fit_nbd(d, cols, zi=False, start=None):
    """NB2-WD (zi=False) or ZINB-WD (zi=True): log(alpha) = d0 + d1*W, by direct MLE (scipy).
    cols must already include W. Parameter order: [count betas..., d0, d1, (g0, g1)]."""
    y = d.attack_count.values.astype(float); X = X_of(d, cols).values; off = d.log_total_flows.values
    Z = X_of(d, [W]).values; Xi = Z if zi else None
    f = lambda th: -_nbd_logobs(th, y, X, off, Z, Xi).sum()
    base = fit_nb(d, cols)
    b0 = np.r_[base.params.values[:-1], np.log(base.params.values[-1]), 0.0]
    starts = [b0] if not zi else [np.r_[b0, g0, 0.0] for g0 in (-3.0, 0.0, 1.7)]
    if start is not None:
        starts.append(np.asarray(start))
    best = None
    for s0 in starts:
        r1 = minimize(f, s0, method="BFGS", options=dict(maxiter=5000))
        r2 = minimize(f, r1.x, method="Nelder-Mead", options=dict(maxiter=30000, xatol=1e-9, fatol=1e-9))
        r3 = minimize(f, r2.x, method="BFGS", options=dict(maxiter=5000))
        for r in (r1, r2, r3):
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
    k = len(best.x)
    return dict(x=best.x, llf=-best.fun, k=k, AIC=2 * best.fun + 2 * k, BIC=2 * best.fun + k * np.log(len(y)), cols=list(cols), zi=zi)


def start_zinbwd_dari_zinbw(r_zinbw):
    """Starting values for ZINB-WD from the statsmodels ZINB-W fit (statsmodels order: inflate(2), count(k), alpha)."""
    p = r_zinbw.params.values
    return np.r_[p[2:-1], np.log(p[-1]), 0.0, p[:2]]


def logobs_nbd(m, d):
    y = d.attack_count.values.astype(float); X = X_of(d, m["cols"]).values; Z = X_of(d, [W]).values
    return _nbd_logobs(m["x"], y, X, d.log_total_flows.values, Z, Z if m["zi"] else None)


def mle_nb(d, cols, infl=None):
    """Direct scipy MLE of NB2 (infl=None) or ZINB (infl = list of zero-component covariates, [] = intercept).
    Used for the 2- and 5-minute aggregation windows, where the statsmodels optimizer sometimes stalls."""
    y = d.attack_count.values.astype(float); X = X_of(d, cols).values; off = d.log_total_flows.values; k = X.shape[1]
    Xi = None if infl is None else (X_of(d, infl).values if infl else np.ones((len(y), 1)))

    def nll(th):
        mu = np.exp(np.clip(X @ th[:k] + off, -50, 50)); r = np.exp(-th[k]); lmr = np.log(r + mu)
        l = gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * (np.log(r) - lmr) + y * (np.log(mu) - lmr)
        if Xi is not None:
            pi = np.clip(expit(Xi @ th[k + 1:]), 1e-12, 1 - 1e-12); l0 = r * (np.log(r) - lmr)
            l = np.where(y == 0, np.log(pi + (1 - pi) * np.exp(l0)), np.log(1 - pi) + l)
        return -l.sum()
    b0 = np.r_[np.log(y.sum() / np.exp(off).sum()), np.zeros(k - 1)]
    rp = minimize(lambda b: -(y * (X @ b + off) - np.exp(np.clip(X @ b + off, -50, 50))).sum(), b0, method="BFGS")
    best = None
    for la in [0.0, -2.0, 1.0]:
        for g0 in ([None] if Xi is None else [-3.0, 0.0, 2.0]):
            th0 = np.r_[rp.x, la] if Xi is None else np.r_[rp.x, la, g0, np.zeros(Xi.shape[1] - 1)]
            r1 = minimize(nll, th0, method="BFGS", options=dict(maxiter=5000))
            r2 = minimize(nll, r1.x, method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-8, fatol=1e-8))
            r3 = minimize(nll, r2.x, method="BFGS", options=dict(maxiter=5000))
            for r in (r1, r2, r3):
                if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                    best = r
    return -best.fun, len(best.x)


def bb_logpmf(y, n, a, b):
    return gammaln(n + 1) - gammaln(y + 1) - gammaln(n - y + 1) + betaln(y + a, n - y + b) - betaln(a, b)


def fit_bb(d, cols, infl=None, disp=None):
    """Beta-binomial (infl=None) or zero-inflated beta-binomial (infl = list of zero-component covariates) for y out of T flows.
    disp = None (single dispersion) or list of covariates for log(phi), e.g. [W] for session-specific dispersion (BB-WD).
    Parameter order: [proportion betas (k), log-phi deltas (kz), zero-component gammas]."""
    y = d.attack_count.values.astype(float); T = d.total_flows.values.astype(float)
    X = X_of(d, cols).values; k = X.shape[1]
    Z = X_of(d, disp).values if disp else np.ones((len(y), 1)); kz = Z.shape[1]
    Xi = None if infl is None else (X_of(d, infl).values if infl else np.ones((len(y), 1)))
    glm = sm.GLM(np.c_[y, T - y], X, family=sm.families.Binomial()).fit()

    def nll(th):
        p = np.clip(expit(X @ th[:k]), 1e-10, 1 - 1e-10); phi = np.exp(np.clip(Z @ th[k:k + kz], -30, 30))
        l = bb_logpmf(y, T, p * phi, (1 - p) * phi)
        if Xi is not None:
            pi = np.clip(expit(Xi @ th[k + kz:]), 1e-12, 1 - 1e-12)
            l0 = bb_logpmf(0.0, T, p * phi, (1 - p) * phi)
            l = np.where(y == 0, np.log(pi + (1 - pi) * np.exp(l0)), np.log(1 - pi) + l)
        return -l.sum()
    best = None
    for lphi in [0.0, 2.0]:
        for g0 in ([None] if Xi is None else [0.0, 2.0, -2.0]):
            d0 = np.r_[lphi, np.zeros(kz - 1)]
            th0 = np.r_[glm.params, d0] if Xi is None else np.r_[glm.params, d0, g0, np.zeros(Xi.shape[1] - 1)]
            r1 = minimize(nll, th0, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=40000, xatol=1e-8, fatol=1e-8))
            r2 = minimize(nll, r1.x, method="BFGS")
            r = r2 if r2.fun <= r1.fun else r1
            if best is None or r.fun < best.fun:
                best = r
    # polishing: the BB likelihood is flat near the optimum, so BFGS/Nelder-Mead may stop slightly before the maximum
    x, f = best.x, best.fun
    for _ in range(4):
        maju = False
        for metode, opsi in [("Powell", dict(maxiter=50000, xtol=1e-10, ftol=1e-12)),
                             ("Nelder-Mead", dict(maxiter=50000, maxfev=50000, xatol=1e-10, fatol=1e-10)), ("BFGS", {})]:
            r = minimize(nll, x, method=metode, options=opsi)
            if np.isfinite(r.fun) and r.fun < f - 1e-9:
                x, f, maju = r.x, r.fun, True
        if not maju:
            break
    npar = len(x)
    return dict(llf=-f, k=npar, AIC=2 * f + 2 * npar, BIC=2 * f + npar * np.log(len(y)), x=x, disp=disp)


def ringkas(nama, llf, k, n):
    return dict(model=nama, parameter=k, log_likelihood=llf, AIC=-2 * llf + 2 * k, BIC=-2 * llf + k * np.log(n))


# ---------------------------------------------------------------------------
# 4. Inference
# ---------------------------------------------------------------------------
def hac_se(r, L=L_HAC, putus=None):
    """Newey-West (Bartlett) sandwich SE from the per-observation scores of a statsmodels model.
    putus: session labels; cross-session covariances are set to zero."""
    p = r.params.values
    S = r.model.score_obs(p)
    Hinv = np.linalg.inv(r.model.hessian(p))
    meat = S.T @ S
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        A, B = S[l:], S[:-l]
        if putus is not None:
            sama = putus[l:] == putus[:-l]
            A, B = A[sama], B[sama]
        G = A.T @ B
        meat += w * (G + G.T)
    return np.sqrt(np.diag(Hinv @ meat @ Hinv))


def lrv(m, L, putus=None):
    """Newey-West long-run variance of the series m."""
    e = m - m.mean(); v = e @ e / len(e)
    for l in range(1, L + 1):
        a, b = e[l:], e[:-l]
        if putus is not None:
            s = putus[l:] == putus[:-l]; a, b = a[s], b[s]
        v += 2 * (1 - l / (L + 1)) * (a @ b) / len(e)
    return v


def vuong_hac(ll1, ll2, L=0, putus=None):
    """Vuong statistic (positive = model 1 is better), HAC variance with lag L."""
    m = ll1 - ll2
    return np.sqrt(len(m)) * m.mean() / np.sqrt(lrv(m, L, putus))


def diebold_mariano(dl, L=20):
    """Diebold-Mariano test for per-observation log-score differences dl (positive = first model is better)."""
    e = dl - dl.mean(); v = e @ e / len(e)
    for l in range(1, min(L, len(e) - 1) + 1):
        v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / len(e)
    s = dl.mean() / np.sqrt(v / len(e))
    return s, 2 * stats.norm.sf(abs(s))


def lr_campuran(lr, k):
    """LR p-value for a parameter on the boundary (Self & Liang): k=1 -> 0.5*chi2(1); k=2 -> chi2(2) as a conservative reference.
    NOTE: these p-values are NOT reported in the article because the zeros are clustered in one time block."""
    return 0.5 * stats.chi2.sf(lr, 1) if k == 1 else stats.chi2.sf(lr, k)


# ---------------------------------------------------------------------------
# 5. Prediction
# ---------------------------------------------------------------------------
def nb_logpmf(y, mu, a):
    r = 1.0 / a
    return gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * (np.log(r) - np.log(r + mu)) + y * (np.log(mu) - np.log(r + mu))


def pred(jenis, r, d, cols, infl=None):
    """For data d: (per-observation predictive log-probability, zero probability, expected value).
    jenis (type): 'poisson' | 'nb' | 'zinb' | 'hurdle' | 'nbd'."""
    y = d.attack_count.values.astype(float); off = d.log_total_flows.values
    if jenis == "poisson":
        mu = np.exp(X_of(d, cols).values @ r.params.values + off)
        return stats.poisson.logpmf(y, mu), np.exp(-mu), mu
    if jenis == "nb":
        p = r.params.values; mu = np.exp(X_of(d, cols).values @ p[:-1] + off)
        return nb_logpmf(y, mu, p[-1]), np.exp(nb_logpmf(0.0, mu, p[-1])), mu
    if jenis == "zinb":
        Xi = X_of(d, infl).values if infl else np.ones((len(d), 1)); ki = Xi.shape[1]
        p = r.params.values; pi = expit(Xi @ p[:ki]); mu = np.exp(X_of(d, cols).values @ p[ki:-1] + off)
        l = nb_logpmf(y, mu, p[-1]); l0 = nb_logpmf(0.0, mu, p[-1])
        ll = np.where(y == 0, np.log(pi + (1 - pi) * np.exp(l0)), np.log(1 - pi) + l)
        return ll, pi + (1 - pi) * np.exp(l0), (1 - pi) * mu
    if jenis == "hurdle":
        Xz = X_of(d, r["infl"]).values if r["infl"] else np.ones((len(d), 1))
        ppos = expit(Xz @ r["rz"].params.values); pc = r["rc"].params.values
        mu = np.exp(X_of(d, r["cols"]).values @ pc[:-1] + off); l0 = nb_logpmf(0.0, mu, pc[-1])
        lpos = np.log(ppos) + nb_logpmf(y, mu, pc[-1]) - np.log1p(-np.exp(l0))
        ll = np.where(y == 0, np.log(1 - ppos), lpos)
        return ll, 1 - ppos, ppos * mu / (1 - np.exp(l0))
    if jenis == "nbd":
        X = X_of(d, r["cols"]).values; Z = X_of(d, [W]).values; k = X.shape[1]
        mu = np.exp(X @ r["x"][:k] + off); a = np.exp(Z @ r["x"][k:k + 2])
        l0 = np.exp(nb_logpmf(0.0, mu, a))
        if r["zi"]:
            pi = expit(Z @ r["x"][k + 2:]); return logobs_nbd(r, d), pi + (1 - pi) * l0, (1 - pi) * mu
        return logobs_nbd(r, d), l0, mu
    raise ValueError(jenis)


def batas_kronologis(d_utama, proporsi=0.8):
    """Start time of the chronological test set, computed from the main data."""
    return d_utama.flow_start_dt.iloc[int(proporsi * len(d_utama))]


def bagi_kronologis(d, batas):
    """Chronological validation: training = before `batas` (boundary), test = from `batas` on (same boundary for all covariate sets)."""
    return (d[d.flow_start_dt < batas].reset_index(drop=True), d[d.flow_start_dt >= batas].reset_index(drop=True))


def bagi_per_sesi(d, proporsi=0.8):
    """Within-session validation: last 20% of each session as test data. Returns (training, test_session1, test_session2)."""
    tr, te = [], []
    for w in [0, 1]:
        s = d[d[W] == w].sort_values("flow_start_dt"); c = int(proporsi * len(s))
        tr.append(s.iloc[:c]); te.append(s.iloc[c:])
    return pd.concat(tr).reset_index(drop=True), te[0].reset_index(drop=True), te[1].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Comparison with reported numbers
# ---------------------------------------------------------------------------
HASIL_CEK = []


def cek(label, nilai, naskah, tol):
    """Compare computed values with reported numbers (absolute difference <= tol counts as a match)."""
    ok = bool(np.isfinite(nilai) and abs(nilai - naskah) <= tol)
    HASIL_CEK.append(dict(angka=label, hasil_hitung=nilai, di_naskah=naskah, toleransi=tol, cocok=ok))
    print(f"{'COCOK ' if ok else 'BEDA  '} {label}: hitung = {nilai:,.4f} | naskah = {naskah:,.4f}")
    return ok


def ringkasan_cek(nama_file=None):
    t = pd.DataFrame(HASIL_CEK)
    print(f"\n{int(t.cocok.sum())} dari {len(t)} angka cocok dengan naskah.")
    if (~t.cocok).any():
        print("Yang tidak cocok:"); print(t[~t.cocok].to_string(index=False))
    if nama_file:
        t.to_csv(nama_file, index=False)
    return t


# ---------------------------------------------------------------------------
# 7. Beta-binomial prediction
# ---------------------------------------------------------------------------
def pred_bb(m, d, cols, infl=None):
    """For a fit_bb result (m) on data d: (predictive log-probability, zero probability, expected value).
    cols = covariates of the proportion part; infl = None (BB) or list of zero-component covariates ([] = intercept)."""
    y = d.attack_count.values.astype(float); T = d.total_flows.values.astype(float)
    X = X_of(d, cols).values; k = X.shape[1]; th = m["x"]
    Z = X_of(d, m["disp"]).values if m.get("disp") else np.ones((len(y), 1)); kz = Z.shape[1]
    p = np.clip(expit(X @ th[:k]), 1e-10, 1 - 1e-10); phi = np.exp(Z @ th[k:k + kz])
    a, b = p * phi, (1 - p) * phi
    l = bb_logpmf(y, T, a, b); p0 = np.exp(bb_logpmf(0.0, T, a, b)); ey = T * p
    if infl is not None:
        Xi = X_of(d, infl).values if infl else np.ones((len(y), 1))
        pi = np.clip(expit(Xi @ th[k + kz:]), 1e-12, 1 - 1e-12)
        l = np.where(y == 0, np.log(pi + (1 - pi) * p0), np.log(1 - pi) + l)
        p0 = pi + (1 - pi) * p0; ey = (1 - pi) * ey
    return l, p0, ey
