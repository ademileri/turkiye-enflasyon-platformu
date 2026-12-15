"""Nihai Villani (2009) Mean-Adjusted BVARX-SVO Çekirdek Motoru (Bağımsız Üretim Modülü).

Spesifikasyon (Nihai Final Model):
  - Endojen (n = 10, Saf Cholesky):
      OIL -> IMPORT -> BASKET -> OGAP (MVF_Genis_Issizlik) -> WAGE
      -> ADMPRIC -> ENERGCPI -> FOOD -> SERV -> CORED   [PPI hariç]
  - Dışsal (m_exo = 9):
      FDEM, DUMCOV1..DUMCOV4 (2020Q1-2020Q4), S_Q1, S_Q2, S_Q3 (ortalanmış mevsimsel kuklalar),
      d_PENSION_BILL_RAW = Δln(SGK Resmi Emekli Sayısı × Ortalama Emekli Maaşı)
      [KESİN SIFIR KISITI: d_PENSION_BILL_RAW yalnızca OGAP (3), SERV (8) ve CORED (9) denklemlerine girer]
  - Ortalama Düzeltme (Villani, 2009):
      2021Q4 kırılmalı (R1: 2005Q2-2021Q3, R2: 2021Q4+), VAR denklemleri sabitsiz (c = 0)
  - Önsel & Oynaklık:
      Minnesota (p = 2, lam1 = 0.3162 [Chan bvar.ml.ncp optimumu], lam2 = 0.80, lam3 = 1.0)
      + CCMM (2022) / Chan (2023) Outlier-Adjusted Stochastic Volatility (SVO) + KSC (1998) AR(1) SV
  - Koşullu Tahmin:
      Waggoner & Zha (1999) kesin koşullu ve koşulsuz öngörü motoru.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, cholesky_banded, cho_solve_banded, solve_triangular
from scipy.stats import norm

PROJ_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJ_DIR / "data"
MVF_PATH = DATA_DIR / "master_all_methods_output_gap.csv"

ENDO_COLS = ["OIL", "IMPORT", "BASKET", "OGAP_MVF_GENIS", "WAGE", "ADMPRIC", "ENERGCPI", "FOOD", "BASICGOOD", "SERV", "CORED"]
ENDO_NAMES = ["OIL", "IMPORT", "BASKET", "OGAP", "WAGE", "ADMPRIC", "ENERGCPI", "FOOD", "BASICGOOD", "SERV", "CORED"]
EXO_NAMES = [
    "FDEM", "DUMCOV1", "DUMCOV2", "DUMCOV3", "DUMCOV4",
    "S_Q1", "S_Q2", "S_Q3",
    "d_PENSION_BILL_RAW", "d_PENSION_BILL_RAW_L1", "DUM2023Q1",
]

IDX_OGAP = 3
IDX_WAGE = 4
IDX_ADMPRIC = 5
IDX_ENERGCPI = 6
IDX_FOOD = 7
IDX_BASICGOOD = 8
IDX_SERV = 9
IDX_CORED = 10
PENS_EXO_IDX = 8
PENS_L1_EXO_IDX = 9
DUM2023Q1_EXO_IDX = 10
BREAK_QUARTER = "2021q4"

# 11-Değişkenli Nihai Spesifikasyon:
#  - Sepet ağırlığı merkezli A0 önseli (CORED satırı: BASICGOOD %32, SERV %32.5, FOOD %12, ENERGCPI %10, ADMPRIC %2, OGAP %4)
#  - PENSION: d_PENS(t) -> OGAP (serbest 10.0), FOOD/BASICGOOD/SERV (sıkı 0.08), CORED (kapalı -> 8Ç ~%11.6)
#  - OGAP Phillips Eğrisi Önseli: B[CORED, OGAP_{t-1}] ~ N(0.26, 0.045), B[SERV, OGAP_{t-1}] ~ N(0.22, 0.045)
A0_CORED_PRIOR_MU = {
    IDX_OGAP: -0.040, IDX_ADMPRIC: -0.020, IDX_ENERGCPI: -0.100,
    IDX_FOOD: -0.120, IDX_BASICGOOD: -0.320, IDX_SERV: -0.325,
}
A0_CORED_PRIOR_SD = {
    IDX_OGAP: 0.030, IDX_ADMPRIC: 0.040, IDX_ENERGCPI: 0.040,
    IDX_FOOD: 0.040, IDX_BASICGOOD: 0.035, IDX_SERV: 0.045,
}
PENS_PRICE_PRIOR_SCALE = 0.08
OGAP_B0_CORED = 0.26
OGAP_B0_SERV = 0.22
OGAP_B0_SD = 0.045

FINAL_HYPER = {
    "p": 2,
    "lam1": 0.3162,
    "lam2": 0.80,
    "lam3": 1.0,
    "H_irf": 12,
    "nsim": 10000,
    "burnin": 3000,
    "seed": 2026,
}

# Villani (2009) 2021Q4 rejim ortalamaları (ondalık çeyreklik, n = 11)
TWO_REGIME_MASK = np.array([False, False, True, False, True, True, True, True, True, True, True], dtype=bool)
PSI0_FREE = np.array([
    0.0000,                  # OIL (tek rejim = %0.00)
    0.0060,                  # IMPORT (tek rejim = %0.60)
    0.0295, 0.0420,          # BASKET (R1 -> R2 %4.20 [%3.9-%4.5])
    0.0000,                  # OGAP (tek rejim = %0.00)
    0.0410, 0.0500,          # WAGE (R1 %4.10 -> R2 %5.00 [%4.8-%5.2])
    0.0255, 0.0450,          # ADMPRIC (R1 -> R2 %4.50 [%4.2-%4.8])
    0.0245, 0.0450,          # ENERGCPI
    0.0290, 0.0445,          # FOOD (R1 -> R2 %4.45 [%4.2-%4.7])
    0.0200, 0.0380,          # BASICGOOD (R1 %2.00 -> R2 %3.80 [%3.45-%4.15])
    0.0230, 0.0445,          # SERV (R1 -> R2 %4.45 [%4.2-%4.7])
    0.0230, 0.0425,          # CORED (R1 %2.30 -> R2 %4.25 [%3.75-%4.75])
])
PSI_SD_FREE = np.array([
    0.0050, 0.0050,
    0.0075, 0.0030,          # BASKET R2 sıkı [%3.9-%4.5]
    0.0010,
    0.0050, 0.0020,          # WAGE R2 sıkı [%4.8-%5.2]
    0.0075, 0.0030,          # ADMPRIC R2 sıkı [%4.2-%4.8]
    0.0075, 0.0150,
    0.0075, 0.0025,          # FOOD R2 sıkı [%4.2-%4.7]
    0.0075, 0.0035,          # BASICGOOD R2 [%3.45-%4.15]
    0.0075, 0.0025,          # SERV R2 sıkı [%4.2-%4.7]
    0.0050, 0.0050,
])

# Kim-Shephard-Chib (1998) 7-bileşenli normal karışım sabitleri
KSC_P = np.array([0.0073, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.2575])
KSC_M = np.array([-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819]) - 1.2704
KSC_V = np.array([5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261])
KSC_SD = np.sqrt(KSC_V)
KSC_LOG_P_OVER_SD = np.log(KSC_P) - np.log(KSC_SD)

OUTLIER_GRID = np.arange(1.0, 11.0)
LOG_OUTLIER_GRID = np.log(OUTLIER_GRID)

# Villani (2009) uzun dönem denge tutarlılığı için dışsal değişken denge seviyeleri
FDEM_EQ_MEAN = 0.005        # %0.50/çeyrek (tüm örneklem)
PENSION_EQ_MEAN_R1 = 0.040  # %4.00/çeyrek (2005Q2–2021Q3)
PENSION_EQ_MEAN_R2 = 0.048  # %4.80/çeyrek (2021Q4 sonrası)


def get_exo_mask() -> np.ndarray:
    mask = np.ones((len(ENDO_NAMES), len(EXO_NAMES)), dtype=bool)
    # 11-Değişkenli Nihai: d_PENSION(t) -> OGAP, FOOD, BASICGOOD, SERV (CORED doğrudan kapalı — 4 alt bileşen modelde!)
    mask[:, PENS_EXO_IDX] = np.array(
        [i in (IDX_OGAP, IDX_FOOD, IDX_BASICGOOD, IDX_SERV) for i in range(len(ENDO_NAMES))], dtype=bool
    )
    # d_PENSION_BILL_RAW_L1 YALNIZCA OGAP (pozitif talep kanalı) denklemine girer
    mask[:, PENS_L1_EXO_IDX] = np.array(
        [i == IDX_OGAP for i in range(len(ENDO_NAMES))], dtype=bool
    )
    # DUM2023Q1 (Kahramanmaraş depremi kuklası) tüm denklemlere girer
    mask[:, DUM2023Q1_EXO_IDX] = True
    return mask


# 2026Q4 henüz resmi açıklanmayan 2 seri için BVAR koşullu nowcast tamamlaması
# (2026Q4'ün açıklanan 8 gerçekleşmesi: OIL, IMPORT, BASKET, ADMPRIC, ENERGCPI, FOOD, SERV, CORED=%5.60 üzerine koşullu)
NOWCAST_2026Q4_OGAP = -0.007876
NOWCAST_2026Q4_WAGE = 0.05000
RETIREE_TREND_QTR_2026 = 0.005  # 2025 çeyreklik emekli sayısı artış trendi (~%0.50/çeyrek)


def load_final_dataset(end_date: str | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Ana veri setini 2005Q2–2026Q4 aralığında eksiksiz yükler; MVF_Genis_Issizlik, PENSION_BILL ve mevsimsel kuklaları birleştirir."""
    df = pd.read_excel(DATA_DIR / "data.xlsx", sheet_name="data").rename(columns={"Unnamed: 0": "date"})
    df["date"] = df["date"].astype(str).str.strip().str.lower()
    df = df[df["date"].str.match(r"^20(0[5-9]|1[0-9]|2[0-9])q[1-4]$")].reset_index(drop=True)

    mvf = pd.read_csv(MVF_PATH)
    mvf["date"] = mvf["Tarih"].str.replace("-Q", "q").str.lower()
    mvf["OGAP_MVF_GENIS"] = mvf["MVF_Genis_Issizlik"] / 100.0
    sub = df.merge(mvf[["date", "OGAP_MVF_GENIS"]], on="date", how="left").reset_index(drop=True)

    # 2026Q4 henüz açıklanmayan OGAP ve WAGE için koşullu nowcast tamamlaması
    m_26q4 = sub["date"] == "2026q4"
    if m_26q4.any():
        if pd.isna(sub.loc[m_26q4, "OGAP_MVF_GENIS"]).any():
            sub.loc[m_26q4, "OGAP_MVF_GENIS"] = NOWCAST_2026Q4_OGAP
        if pd.isna(sub.loc[m_26q4, "WAGE"]).any():
            sub.loc[m_26q4, "WAGE"] = NOWCAST_2026Q4_WAGE

    # Resmi SGK emekli fatura endeksi (2005Q2–2025Q4) + 2026Q1–2026Q4 PENSION verisiyle kesintisiz uzatma
    raw_pb = pd.read_excel(DATA_DIR / "pension_bill_raw.xlsx")
    raw_pb["date"] = raw_pb["date"].astype(str).str.strip().str.lower()
    pb_col = [c for c in raw_pb.columns if "PENSION_BILL_NOM" in str(c)][0]
    pb_map = dict(zip(raw_pb["date"], raw_pb[pb_col].to_numpy(float)))

    pb_nom = np.full(len(sub), np.nan, dtype=float)
    for i, dt in enumerate(sub["date"]):
        if dt in pb_map:
            pb_nom[i] = pb_map[dt]
        elif i > 0 and np.isfinite(pb_nom[i - 1]):
            p_inc = float(sub.loc[i, "PENSION"]) if pd.notna(sub.loc[i, "PENSION"]) else 0.0
            pb_nom[i] = pb_nom[i - 1] * (1.0 + RETIREE_TREND_QTR_2026) * (1.0 + p_inc)

    sub["PENSION_BILL_NOM"] = pb_nom
    sub["d_PENSION_BILL_RAW"] = np.log(sub["PENSION_BILL_NOM"]).diff()
    sub.loc[0, "d_PENSION_BILL_RAW"] = sub["d_PENSION_BILL_RAW"].iloc[1]

    q_str = sub["date"].str[-2:]
    sub["S_Q1"] = (q_str == "q1").astype(float) - 0.25
    sub["S_Q2"] = (q_str == "q2").astype(float) - 0.25
    sub["S_Q3"] = (q_str == "q3").astype(float) - 0.25
    sub["DUM2023Q1"] = (sub["date"] == "2023q1").astype(float)
    sub["d_PENSION_BILL_RAW_L1"] = sub["d_PENSION_BILL_RAW"].shift(1).bfill()

    if end_date is not None:
        sub = sub[sub["date"] <= end_date.lower()].reset_index(drop=True)

    # Sadece tüm endojen + dışsal değişkenleri tam olan gözlemleri tut
    req_cols = ENDO_COLS + EXO_NAMES
    sub = sub.dropna(subset=req_cols).reset_index(drop=True)

    Y = sub[ENDO_COLS].to_numpy(float)
    X_exo = sub[EXO_NAMES].to_numpy(float)
    is_r2 = (sub["date"] >= BREAK_QUARTER).to_numpy(float)
    X_exo[:, EXO_NAMES.index("FDEM")] -= FDEM_EQ_MEAN
    nom_p = sub["d_PENSION_BILL_RAW"].to_numpy(float)
    cpi_s = sub["CPI"].to_numpy(float) if "CPI" in sub.columns else sub["CORED"].to_numpy(float)
    dt_u = sub["date"].astype(str).str.upper().tolist()
    pens_ex6 = np.zeros(len(sub), dtype=float)
    for i_p, q_p in enumerate(dt_u):
        if i_p >= 2 and (q_p.endswith("Q1") or q_p.endswith("Q3")):
            cpi6 = (1.0 + cpi_s[i_p - 1]) * (1.0 + cpi_s[i_p - 2]) - 1.0
            pens_ex6[i_p] = nom_p[i_p] - cpi6
        else:
            pens_ex6[i_p] = nom_p[i_p]
    X_exo[:, PENS_EXO_IDX] = pens_ex6
    X_exo[:, PENS_L1_EXO_IDX] = np.r_[0.0, pens_ex6[:-1]]
    D_reg = np.column_stack([1.0 - is_r2, is_r2])
    return sub, Y, X_exo, D_reg


def build_lags_no_const(Y_tilde: np.ndarray, p: int) -> np.ndarray:
    T_all = Y_tilde.shape[0]
    return np.hstack([Y_tilde[p - l : T_all - l, :] for l in range(1, p + 1)])


def resid_var_ar4(Y_all: np.ndarray) -> np.ndarray:
    T_all, n = Y_all.shape
    sig2 = np.zeros(n)
    p0 = 4
    for i in range(n):
        y = Y_all[p0:, i]
        X = np.column_stack([np.ones(T_all - p0)] + [Y_all[p0 - l : T_all - l, i] for l in range(1, p0 + 1)])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        sig2[i] = float((e @ e) / max(len(y) - p0 - 1, 1))
    return np.maximum(sig2, 1e-8)


def ksc_ar1_mean(ystar: np.ndarray, h: np.ndarray, mu: float, rho: float, sig2: float, rng: np.random.Generator) -> np.ndarray:
    T = len(h)
    diff = (ystar[:, None] - h[:, None] - KSC_M[None, :]) / KSC_SD[None, :]
    lq = KSC_LOG_P_OVER_SD[None, :] - 0.5 * (diff ** 2)
    lq -= np.max(lq, axis=1, keepdims=True)
    q = np.exp(lq)
    q /= np.sum(q, axis=1, keepdims=True)
    u = rng.random(T)
    S = np.clip(np.sum(u[:, None] > np.cumsum(q, axis=1), axis=1), 0, 6)

    d = KSC_M[S]
    iOmega = 1.0 / KSC_V[S]

    diag_HiSH = np.full(T, 1.0 + rho * rho)
    diag_HiSH[0] = 1.0
    diag_HiSH[-1] = 1.0
    off_HiSH = np.full(T - 1, -rho)

    ab = np.zeros((2, T))
    ab[0, :] = diag_HiSH / sig2 + iOmega
    ab[1, :-1] = off_HiSH / sig2

    HiSH_ones = np.full(T, (1.0 - rho) ** 2)
    HiSH_ones[0] = 1.0 - rho
    HiSH_ones[-1] = 1.0 - rho
    rhs = (mu / sig2) * HiSH_ones + iOmega * (ystar - d)

    c_band = cholesky_banded(ab, lower=True)
    h_hat = cho_solve_banded((c_band, True), rhs)

    eps = rng.standard_normal(T)
    z = np.empty(T)
    z[-1] = eps[-1] / c_band[0, -1]
    for t in range(T - 2, -1, -1):
        z[t] = (eps[t] - c_band[1, t] * z[t + 1]) / c_band[0, t]
    return h_hat + z


def sv_params(h: np.ndarray, mu: np.ndarray, phi: np.ndarray, hyper: dict, rng: np.random.Generator, phi_bnd: float = 0.999):
    T, n = h.shape
    tmp_h = h - mu[None, :]
    e_h = np.vstack([
        tmp_h[0, :] * np.sqrt(1.0 - phi ** 2),
        tmp_h[1:, :] - phi[None, :] * tmp_h[:-1, :],
    ])
    sig2 = 1.0 / rng.gamma(hyper["nuh"] + T / 2.0, 1.0 / (hyper["Sh"] + 0.5 * np.sum(e_h ** 2, axis=0)))

    Kphi = 1.0 / hyper["Vphi"] + np.sum(tmp_h[:-1, :] ** 2, axis=0) / sig2
    phi_hat = (hyper["phi0"] / hyper["Vphi"] + np.sum(tmp_h[:-1, :] * tmp_h[1:, :], axis=0) / sig2) / Kphi
    phic = phi_hat + rng.standard_normal(n) / np.sqrt(Kphi)
    for ii in range(n):
        if abs(phic[ii]) < phi_bnd:
            g_new = 0.5 * np.log(1.0 - phic[ii] ** 2) - 0.5 * (1.0 - phic[ii] ** 2) / sig2[ii] * (tmp_h[0, ii] ** 2)
            g_old = 0.5 * np.log(1.0 - phi[ii] ** 2) - 0.5 * (1.0 - phi[ii] ** 2) / sig2[ii] * (tmp_h[0, ii] ** 2)
            if np.log(rng.random()) < (g_new - g_old):
                phi[ii] = phic[ii]

    Kmu = 1.0 / hyper["Vmu"] + ((1.0 - phi ** 2) + (T - 1) * ((1.0 - phi) ** 2)) / sig2
    mu_hat = (
        hyper["mu0"] / hyper["Vmu"]
        + (1.0 - phi ** 2) / sig2 * h[0, :]
        + (1.0 - phi) / sig2 * np.sum(h[1:, :] - phi[None, :] * h[:-1, :], axis=0)
    ) / Kmu
    mu = mu_hat + rng.standard_normal(n) / np.sqrt(Kmu)
    return mu, phi, sig2


def sample_outliers_ccmm(E_stru: np.ndarray, h: np.ndarray, p_out: np.ndarray, rng: np.random.Generator, a_o: float = 1.0, b_o: float = 15.0):
    T, n = E_stru.shape
    o_mat = np.ones((T, n))
    p_new = np.empty(n)
    grid2 = OUTLIER_GRID ** 2
    n_tail = len(OUTLIER_GRID) - 1
    for ii in range(n):
        pi = np.clip(p_out[ii], 1e-4, 0.5)
        log_prior = np.empty(len(OUTLIER_GRID))
        log_prior[0] = np.log(1.0 - pi)
        log_prior[1:] = np.log(pi / n_tail)
        e2_scaled = (E_stru[:, ii] ** 2) * np.exp(-h[:, ii])
        log_post = log_prior[None, :] - LOG_OUTLIER_GRID[None, :] - 0.5 * e2_scaled[:, None] / grid2[None, :]
        log_post -= np.max(log_post, axis=1, keepdims=True)
        probs = np.exp(log_post)
        probs /= np.sum(probs, axis=1, keepdims=True)
        u = rng.random(T)
        idx = np.clip(np.sum(u[:, None] > np.cumsum(probs, axis=1), axis=1), 0, len(OUTLIER_GRID) - 1)
        o_mat[:, ii] = OUTLIER_GRID[idx]
        n_out = float(np.sum(idx > 0))
        p_new[ii] = rng.beta(a_o + n_out, b_o + (T - n_out))
    return o_mat, p_new


def alp_tri_cs_svo(E: np.ndarray, h: np.ndarray, o_mat: np.ndarray, Valp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cholesky A0 alt-üçgen örneklemesi (B1: CORED satırında sepet ağırlığı merkezli 2x yumuşak bilgilendirici önsel)."""
    _, n = E.shape
    Atri = np.eye(n)
    cnt = 0
    for ii in range(1, n):
        X_a = -E[:, :ii]
        w = np.exp(-h[:, ii]) / (o_mat[:, ii] ** 2)
        Xw = X_a.T * w[None, :]
        v_prior = Valp[cnt : cnt + ii].copy()
        m_prior = np.zeros(ii)
        if ii == IDX_CORED:
            for j, mu_neg in A0_CORED_PRIOR_MU.items():
                m_prior[j] = mu_neg
                v_prior[j] = A0_CORED_PRIOR_SD[j] ** 2
        iV = np.diag(1.0 / v_prior)
        K = iV + Xw @ X_a
        K = 0.5 * (K + K.T)
        rhs = iV @ m_prior + Xw @ E[:, ii]
        c, low = cho_factor(K, lower=True)
        a_hat = cho_solve((c, low), rhs)
        a_draw = a_hat + solve_triangular(c.T, rng.standard_normal(ii), lower=False)
        Atri[ii, :ii] = a_draw
        cnt += ii
    return Atri


def build_companion(B_lags: np.ndarray, n: int, p: int) -> np.ndarray:
    F = np.zeros((n * p, n * p))
    F[:n, :] = B_lags
    if p > 1:
        F[n:, : n * (p - 1)] = np.eye(n * (p - 1))
    return F


def compute_var_irf(B_lags: np.ndarray, impact_vec: np.ndarray, n: int, p: int, H: int) -> np.ndarray:
    path = np.zeros((H + 1, n))
    for hh in range(H + 1):
        y_h = impact_vec.copy() if hh == 0 else np.zeros(n)
        for ll in range(1, min(p, hh) + 1):
            B_l = B_lags[:, (ll - 1) * n : ll * n]
            y_h += B_l @ path[hh - ll, :]
        path[hh, :] = y_h
    return path


def compute_var_irf_2step(
    B_lags: np.ndarray,
    c0: np.ndarray,
    c1: np.ndarray,
    n: int,
    p: int,
    H: int,
) -> np.ndarray:
    """h=0'da c0 (d_PENS_t) ve h=1'de c1 (d_PENS_{t-1}) girişli 2-adımlı tam dinamik VAR IRF."""
    path = np.zeros((H + 1, n))
    path[0, :] = c0
    for hh in range(1, H + 1):
        y_h = np.zeros(n)
        for ll in range(1, min(p, hh) + 1):
            B_l = B_lags[:, (ll - 1) * n : ll * n]
            y_h += B_l @ path[hh - ll, :]
        if hh == 1:
            y_h += c1
        path[hh, :] = y_h
    return path


def compute_ma_matrices(B_lags: np.ndarray, n: int, p: int, H: int) -> np.ndarray:
    Psi = np.zeros((H + 1, n, n))
    Psi[0] = np.eye(n)
    for hh in range(1, H + 1):
        M = np.zeros((n, n))
        for ll in range(1, min(p, hh) + 1):
            B_l = B_lags[:, (ll - 1) * n : ll * n]
            M += B_l @ Psi[hh - ll]
        Psi[hh] = M
    return Psi


def geweke_z(x: np.ndarray, first: float = 0.1, last: float = 0.5) -> float:
    n = len(x)
    x1, x2 = x[: int(n * first)], x[int(n * (1.0 - last)) :]
    v1 = np.var(x1, ddof=1) / max(len(x1), 1)
    v2 = np.var(x2, ddof=1) / max(len(x2), 1)
    return float((np.mean(x1) - np.mean(x2)) / np.sqrt(max(v1 + v2, 1e-15)))


def inefficiency_factor(x: np.ndarray, max_lag: int = 40) -> float:
    x = x - np.mean(x)
    var = float(np.dot(x, x) / len(x))
    if var <= 1e-15:
        return 1.0
    acc = 1.0
    for k in range(1, min(max_lag, len(x) // 4) + 1):
        ac = float(np.dot(x[:-k], x[k:]) / (len(x) * var))
        w = 1.0 - k / (max_lag + 1.0)
        acc += 2.0 * w * ac
    return float(max(acc, 1.0))


def fit_villani_bvarx_svo(
    Y_all: np.ndarray,
    X_exo_all: np.ndarray,
    D_reg_all: np.ndarray,
    save_posterior: bool = True,
    p: int = 2,
    lam1: float = 0.3162,
    lam2: float = 0.80,
    lam3: float = 1.0,
    H: int = 12,
    nsim: int = 10000,
    burnin: int = 3000,
    seed: int = 2026,
) -> tuple[dict, dict | None]:
    """Nihai Villani Mean-Adjusted BVARX-SVO Gibbs Sampler."""
    rng = np.random.default_rng(seed)
    T_all, n = Y_all.shape
    m_exo = X_exo_all.shape[1]
    T = T_all - p
    k_lag = n * p
    k = k_lag + m_exo
    exo_mask = get_exo_mask()

    n_free_psi = int(np.sum(~TWO_REGIME_MASK) + 2 * np.sum(TWO_REGIME_MASK))
    M_sel = np.zeros((2 * n, n_free_psi))
    col = 0
    psi_map = []
    for ii in range(n):
        if TWO_REGIME_MASK[ii]:
            M_sel[ii, col] = 1.0
            psi_map.append((ii, "R1"))
            col += 1
            M_sel[n + ii, col] = 1.0
            psi_map.append((ii, "R2"))
            col += 1
        else:
            M_sel[ii, col] = 1.0
            M_sel[n + ii, col] = 1.0
            psi_map.append((ii, "SINGLE"))
            col += 1

    iOmega_psi0 = np.diag(1.0 / (PSI_SD_FREE ** 2))
    iOmega_psi0_psi0 = iOmega_psi0 @ PSI0_FREE

    sig2_ar = resid_var_ar4(Y_all)
    X_exo = X_exo_all[p:, :]
    var_exo = np.var(X_exo, axis=0, ddof=1)

    V_lag = np.zeros((n, k_lag))
    for ii in range(n):
        for j in range(k_lag):
            l = j // n + 1
            v_idx = j % n
            if v_idx == ii:
                V_lag[ii, j] = (lam1 / (l ** lam3)) ** 2
            else:
                V_lag[ii, j] = (sig2_ar[ii] / sig2_ar[v_idx]) * ((lam1 * lam2 / (l ** lam3)) ** 2)

    V_exo = np.array([[10.0 * sig2_ar[ii] / max(var_exo[j], 1e-6) for j in range(m_exo)] for ii in range(n)])
    # 11-Değişkenli Nihai: FOOD, BASICGOOD, SERV fiyat denklemlerinde PENSION sıkı büzüştürme (0.08); OGAP serbest (10.0)
    for idx_p in (IDX_FOOD, IDX_BASICGOOD, IDX_SERV):
        V_exo[idx_p, PENS_EXO_IDX] = PENS_PRICE_PRIOR_SCALE * sig2_ar[idx_p] / max(var_exo[PENS_EXO_IDX], 1e-6)

    # OGAP Phillips Eğrisi Bilgilendirici Önseli (B0_prior)
    B0_prior = np.zeros((n, k))
    B0_prior[IDX_CORED, IDX_OGAP] = OGAP_B0_CORED
    B0_prior[IDX_SERV, IDX_OGAP] = OGAP_B0_SERV
    V_lag[IDX_CORED, IDX_OGAP] = OGAP_B0_SD ** 2
    V_lag[IDX_SERV, IDX_OGAP] = OGAP_B0_SD ** 2
    free_cols = [
        np.array(list(range(k_lag)) + [k_lag + j for j in range(m_exo) if exo_mask[ii, j]], dtype=int)
        for ii in range(n)
    ]

    hyper = {
        "nuh": np.full(n, 3.0),
        "Sh": np.full(n, 0.05 * 2.0),
        "phi0": np.full(n, 0.95),
        "Vphi": np.full(n, 0.05 ** 2),
        "mu0": np.zeros(n),
        "Vmu": np.full(n, 100.0),
    }
    Valp = np.ones(n * (n - 1) // 2)
    sv_offset = 1e-4

    psi_free = PSI0_FREE.copy()
    Psi_mat = (M_sel @ psi_free).reshape((2, n)).T
    Y_tilde_all = Y_all - D_reg_all @ Psi_mat.T
    Y_t = Y_tilde_all[p:, :]
    X_t = np.hstack([build_lags_no_const(Y_tilde_all, p), X_exo])

    B = np.zeros((n, k))
    for ii in range(n):
        fc = free_cols[ii]
        Xi = X_t[:, fc]
        B[ii, fc] = np.linalg.solve(Xi.T @ Xi + 0.01 * np.eye(len(fc)), Xi.T @ Y_t[:, ii])
    U = Y_t - X_t @ B.T
    Atri = np.eye(n)
    mu_h = np.log(np.maximum(np.var(U, axis=0), 1e-8))
    h = np.tile(mu_h[None, :], (T, 1))
    o_mat = np.ones((T, n))
    p_out = np.full(n, 0.05)
    sig2_h = 1.0 / rng.gamma(hyper["nuh"], 1.0 / hyper["Sh"])
    phi = np.minimum(hyper["phi0"] + np.sqrt(hyper["Vphi"]) * rng.standard_normal(n), 0.99)

    Y_raw = Y_all[p:, :]
    Y_raw_lags = [Y_all[p - l : T_all - l, :] for l in range(1, p + 1)]
    D_cur = D_reg_all[p:, :]
    D_lags = [D_reg_all[p - l : T_all - l, :] for l in range(1, p + 1)]
    I_n = np.eye(n)

    irf_pens_draws = np.zeros((nsim, H + 1, n))
    pens_ogap_draws = np.zeros(nsim)
    pens_serv_draws = np.zeros(nsim)
    pens_cored_draws = np.zeros(nsim)
    psi_draws = np.zeros((nsim, n_free_psi))
    stable_flags = np.zeros(nsim, dtype=bool)
    cum_c_chol = np.zeros((nsim, H + 1, n))
    cum_o_chol = np.zeros((nsim, H + 1, n))
    fevd_draws = np.zeros((nsim, H + 1, n))

    # Opsiyonel posterior saklama (anında 2026+ senaryo tahminleri için)
    post_B = np.zeros((nsim, n, k), dtype=np.float32) if save_posterior else None
    post_Atri = np.zeros((nsim, n, n), dtype=np.float32) if save_posterior else None
    post_Psi = np.zeros((nsim, n, 2), dtype=np.float32) if save_posterior else None
    post_h_last = np.zeros((nsim, n), dtype=np.float32) if save_posterior else None
    post_mu_h = np.zeros((nsim, n), dtype=np.float32) if save_posterior else None
    post_phi = np.zeros((nsim, n), dtype=np.float32) if save_posterior else None
    post_sig2_h = np.zeros((nsim, n), dtype=np.float32) if save_posterior else None

    for isim in range(nsim + burnin):
        Y_tilde_all = Y_all - D_reg_all @ Psi_mat.T
        Y_t = Y_tilde_all[p:, :]
        X_t = np.hstack([build_lags_no_const(Y_tilde_all, p), X_exo])
        XB = X_t @ B.T
        Ytilde_rot = Y_t @ Atri.T
        inv_var_eff = np.exp(-h) / (o_mat ** 2)

        for ii in range(n):
            fc = free_cols[ii]
            Xi = X_t[:, fc]
            XB_rot = XB @ Atri[ii:, :].T - XB[:, ii : ii + 1] * Atri[ii:, ii][None, :]
            Zi = Ytilde_rot[:, ii:] - XB_rot
            a_col = Atri[ii:, ii]
            w2_t = inv_var_eff[:, ii:] @ (a_col ** 2)
            wz_t = np.sum(inv_var_eff[:, ii:] * a_col[None, :] * Zi, axis=1)
            v_i = np.maximum(np.concatenate([V_lag[ii], V_exo[ii]])[fc], 1e-10)
            K_i = np.diag(1.0 / v_i) + (Xi.T * w2_t[None, :]) @ Xi
            K_i = 0.5 * (K_i + K_i.T)
            c, low = cho_factor(K_i, lower=True)
            b_hat = cho_solve((c, low), (B0_prior[ii, fc] / v_i) + Xi.T @ wz_t)
            b_draw = b_hat + solve_triangular(c.T, rng.standard_normal(len(fc)), lower=False)
            B[ii, :] = 0.0
            B[ii, fc] = b_draw
            XB[:, ii] = Xi @ b_draw

        B_list = [B[:, (l - 1) * n : l * n] for l in range(1, p + 1)]
        C_exo = B[:, k_lag:]
        Z_mat = Y_raw - X_exo @ C_exo.T
        for l in range(p):
            Z_mat = Z_mat - Y_raw_lags[l] @ B_list[l].T
        Z_rot = Z_mat @ Atri.T
        A0_B_list = [Atri @ Bl for Bl in B_list]
        K_psi = iOmega_psi0.copy()
        rhs_psi = iOmega_psi0_psi0.copy()
        for t in range(T):
            U0 = D_cur[t, 0] * Atri
            U1 = D_cur[t, 1] * Atri
            for l in range(p):
                U0 = U0 - D_lags[l][t, 0] * A0_B_list[l]
                U1 = U1 - D_lags[l][t, 1] * A0_B_list[l]
            Ut_full = np.hstack([U0, U1]) @ M_sel
            Ut_w = Ut_full.T * inv_var_eff[t][None, :]
            K_psi += Ut_w @ Ut_full
            rhs_psi += Ut_w @ Z_rot[t]
        K_psi = 0.5 * (K_psi + K_psi.T)
        c_p, low_p = cho_factor(K_psi, lower=True)
        psi_hat = cho_solve((c_p, low_p), rhs_psi)
        psi_free = psi_hat + solve_triangular(c_p.T, rng.standard_normal(n_free_psi), lower=False)
        Psi_mat = (M_sel @ psi_free).reshape((2, n)).T

        Y_tilde_all = Y_all - D_reg_all @ Psi_mat.T
        Y_t = Y_tilde_all[p:, :]
        X_t = np.hstack([build_lags_no_const(Y_tilde_all, p), X_exo])
        E = Y_t - X_t @ B.T

        Atri = alp_tri_cs_svo(E, h, o_mat, Valp, rng)
        E_stru = E @ Atri.T
        o_mat, p_out = sample_outliers_ccmm(E_stru, h, p_out, rng, a_o=1.0, b_o=15.0)
        E_adj = E_stru / o_mat
        for ii in range(n):
            ystar = np.log(E_adj[:, ii] ** 2 + sv_offset)
            h[:, ii] = ksc_ar1_mean(ystar, h[:, ii], mu_h[ii], phi[ii], sig2_h[ii], rng)
        mu_h, phi, sig2_h = sv_params(h, mu_h, phi, hyper, rng)

        if isim >= burnin:
            r = isim - burnin
            psi_draws[r] = psi_free
            pens_ogap_draws[r] = B[IDX_OGAP, k_lag + PENS_EXO_IDX]
            pens_serv_draws[r] = B[IDX_SERV, k_lag + PENS_EXO_IDX]
            pens_cored_draws[r] = B[IDX_CORED, k_lag + PENS_EXO_IDX]

            B_lags = B[:, :k_lag]
            F_comp = build_companion(B_lags, n, p)
            stable_flags[r] = np.max(np.abs(np.linalg.eigvals(F_comp))) < 1.0

            c_pens_t = B[:, k_lag + PENS_EXO_IDX]
            c_pens_l1 = B[:, k_lag + PENS_L1_EXO_IDX]
            irf_pens_draws[r] = compute_var_irf_2step(B_lags, c_pens_t, c_pens_l1, n, p, H)

            A0_inv = solve_triangular(Atri, I_n, lower=True)
            sd_avg = np.exp(0.5 * np.mean(h, axis=0))
            P_chol = A0_inv * sd_avg[None, :]
            Psi_ma = compute_ma_matrices(B_lags, n, p, H)
            Th_chol = np.einsum("hij,jk->hik", Psi_ma, P_chol)
            Th_c = Th_chol[:, IDX_CORED, :]
            cum_c_chol[r] = np.cumsum(Th_c, axis=0)
            cum_o_chol[r] = np.cumsum(np.diagonal(Th_chol, axis1=1, axis2=2), axis=0)
            fevd_num = np.cumsum(Th_c ** 2, axis=0)
            fevd_draws[r] = fevd_num / np.maximum(np.sum(fevd_num, axis=1, keepdims=True), 1e-15)

            if save_posterior:
                post_B[r] = B
                post_Atri[r] = Atri
                post_Psi[r] = Psi_mat
                post_h_last[r] = h[-1]
                post_mu_h[r] = mu_h
                post_phi[r] = phi
                post_sig2_h[r] = sig2_h

    use = stable_flags if np.mean(stable_flags) >= 0.5 else np.ones(nsim, dtype=bool)
    irf_u = irf_pens_draws[use]
    cum_u = np.cumsum(irf_u, axis=1)

    cc, co = cum_c_chol[use], cum_o_chol[use]
    pt_med = np.zeros((H + 1, n))
    pt_p16 = np.zeros((H + 1, n))
    pt_p84 = np.zeros((H + 1, n))
    pt_ppos = np.zeros((H + 1, n))
    for hh in range(H + 1):
        for jj in range(n):
            num, den = cc[:, hh, jj], co[:, hh, jj]
            v = den > 1e-4
            if np.sum(v) > 50:
                rat = 100.0 * (num[v] / den[v])
                pt_med[hh, jj] = float(np.median(rat))
                pt_p16[hh, jj] = float(np.percentile(rat, 16))
                pt_p84[hh, jj] = float(np.percentile(rat, 84))
                pt_ppos[hh, jj] = float(np.mean(rat > 0))

    psi_u = psi_draws[use]
    psi_summary = [
        {
            "var_idx": v_i,
            "var_name": ENDO_NAMES[v_i],
            "regime": r_lbl,
            "prior_pct": 100.0 * float(PSI0_FREE[k_i]),
            "prior_sd_pct": 100.0 * float(PSI_SD_FREE[k_i]),
            "post_med_pct": 100.0 * float(np.median(psi_u[:, k_i])),
            "post_p16_pct": 100.0 * float(np.percentile(psi_u[:, k_i], 16)),
            "post_p84_pct": 100.0 * float(np.percentile(psi_u[:, k_i], 84)),
        }
        for k_i, (v_i, r_lbl) in enumerate(psi_map)
    ]

    summary = {
        "stable_rate": float(np.mean(stable_flags)),
        "n_used": int(np.sum(use)),
        "psi_summary": psi_summary,
        "diag": {
            "geweke_pens_cored": geweke_z(pens_cored_draws),
            "if_pens_cored": inefficiency_factor(pens_cored_draws),
            "geweke_pens_serv": geweke_z(pens_serv_draws),
            "if_pens_serv": inefficiency_factor(pens_serv_draws),
            "geweke_pens_ogap": geweke_z(pens_ogap_draws),
        },
        "irf_q_med": np.median(irf_u, axis=0).tolist(),
        "irf_q_p16": np.percentile(irf_u, 16, axis=0).tolist(),
        "irf_q_p84": np.percentile(irf_u, 84, axis=0).tolist(),
        "irf_cum_med": np.median(cum_u, axis=0).tolist(),
        "irf_cum_p05": np.percentile(cum_u, 5, axis=0).tolist(),
        "irf_cum_p16": np.percentile(cum_u, 16, axis=0).tolist(),
        "irf_cum_p84": np.percentile(cum_u, 84, axis=0).tolist(),
        "irf_cum_p95": np.percentile(cum_u, 95, axis=0).tolist(),
        "cored_prob_pos_cum": np.mean(cum_u[:, :, IDX_CORED] > 0, axis=0).tolist(),
        "serv_prob_pos_cum": np.mean(cum_u[:, :, IDX_SERV] > 0, axis=0).tolist(),
        "passthrough": {
            "pt_med_pct": pt_med.tolist(),
            "pt_p16_pct": pt_p16.tolist(),
            "pt_p84_pct": pt_p84.tolist(),
            "pt_prob_pos": pt_ppos.tolist(),
            "cum_cored_1sd_med_yp": (100.0 * np.median(cc, axis=0)).tolist(),
            "cum_own_1sd_med_yp": (100.0 * np.median(co, axis=0)).tolist(),
        },
        "fevd_cored_med_pct": (100.0 * np.median(fevd_draws[use], axis=0)).tolist(),
    }

    posterior = None
    if save_posterior:
        posterior = {
            "B": post_B[use],
            "Atri": post_Atri[use],
            "Psi_mat": post_Psi[use],
            "h_last": post_h_last[use],
            "mu_h": post_mu_h[use],
            "phi": post_phi[use],
            "sig2_h": post_sig2_h[use],
            "Y_last_p": Y_all[-p:].astype(np.float64),
            "D_last_p": D_reg_all[-p:].astype(np.float64),
            "last_pens_dev": np.array([float(X_exo_all[-1, PENS_EXO_IDX])], dtype=np.float64),
        }
    return summary, posterior


def forecast_from_posterior(
    posterior: dict,
    X_exo_f: np.ndarray,
    D_reg_f: np.ndarray,
    Y_cond: np.ndarray | None = None,
    actual_cored: np.ndarray | None = None,
    p: int = 2,
    seed: int = 2026,
) -> dict:
    """Kayıtlı posterior çekimleriyle < 1 saniyede Waggoner-Zha koşullu veya koşulsuz tahmin üretir.

    Parametreler:
      - X_exo_f : (H_f, m_exo) gelecek dönem dışsal matrisi (FDEM, DUMCOV=0, S_Q1..S_Q3, d_PENSION_BILL_RAW)
      - D_reg_f : (H_f, 2) rejim matrisi (2021Q4 sonrası için [0, 1])
      - Y_cond  : (H_f, n) isteğe bağlı koşullama matrisi; bilinen hücreler ondalık değer, serbest/tahmin edilecek
                  hücreler np.nan olarak verilir. (Tamamen None ise tüm n değişken koşulsuz simüle edilir.)
    """
    rng = np.random.default_rng(seed)
    B_all = posterior["B"].astype(np.float64)
    Atri_all = posterior["Atri"].astype(np.float64)
    Psi_all = posterior["Psi_mat"].astype(np.float64)
    h_last_all = posterior["h_last"].astype(np.float64)
    mu_h_all = posterior["mu_h"].astype(np.float64)
    phi_all = posterior["phi"].astype(np.float64)
    sig2_h_all = posterior["sig2_h"].astype(np.float64)
    Y_last_p = posterior["Y_last_p"].astype(np.float64)
    D_last_p = posterior["D_last_p"].astype(np.float64)

    R, n, k = B_all.shape
    H_f = X_exo_f.shape[0]
    k_lag = n * p
    I_n = np.eye(n)

    draws_all = np.zeros((R, H_f, n))
    log_lik_cored = np.zeros((R, H_f)) if actual_cored is not None else None

    # Kesin tahmin ayrıştırması depoları (CORED satırı için — hem indirgenmiş hem Yapısal Cholesky)
    dc_mean = np.zeros((R, H_f))
    dc_lags = np.zeros((R, H_f))
    dc_fdem = np.zeros((R, H_f))
    dc_seas = np.zeros((R, H_f))
    dc_pens = np.zeros((R, H_f))
    dc_contemp = np.zeros((R, H_f, n - 1))

    # Yapısal Cholesky (eşanlı t + gecikmeli t-1..p + Villani ortalaması açılımlı) depoları
    sdc_const = np.zeros((R, H_f))
    sdc_by_var = np.zeros((R, H_f, n))
    sdc_pens = np.zeros((R, H_f))
    sdc_fdem = np.zeros((R, H_f))
    sdc_seas = np.zeros((R, H_f))

    idx_fdem = EXO_NAMES.index("FDEM")
    idx_s1 = EXO_NAMES.index("S_Q1")
    idx_s3 = EXO_NAMES.index("S_Q3")

    for r in range(R):
        B_lags = B_all[r, :, :k_lag]
        C_exo = B_all[r, :, k_lag:]
        Atri = Atri_all[r]
        Psi_mat = Psi_all[r]
        mu_f = D_reg_f @ Psi_mat.T
        hist = Y_last_p - D_last_p @ Psi_mat.T  # (p, n)
        raw_hist = Y_last_p.copy()               # (p, n) ham geçmiş

        # Yapısal Cholesky katsayıları (CORED satırı): A0 * y_t = c* + Phi_s * y_{t-1..p} + Gamma_s * x_t + u_t
        B_str = Atri @ B_all[r]
        a_contemp = -Atri[IDX_CORED, :].copy()
        a_contemp[IDX_CORED] = 0.0
        phi_s_lags = [B_str[IDX_CORED, (l - 1) * n : l * n] for l in range(1, p + 1)]
        phi_s_sum = sum(phi_s_lags)
        gamma_s = B_str[IDX_CORED, k_lag:]

        h_cur = h_last_all[r].copy()
        mu_h, phi, sig2_h = mu_h_all[r], phi_all[r], sig2_h_all[r]

        for hh in range(H_f):
            h_cur = mu_h + phi * (h_cur - mu_h) + np.sqrt(sig2_h) * rng.standard_normal(n)
            sd_vec = np.exp(0.5 * h_cur)

            xlag = np.concatenate([hist[-l] for l in range(1, p + 1)])
            lag_part = B_lags @ xlag
            exo_part = C_exo @ X_exo_f[hh]
            yhat = lag_part + exo_part

            # Satır satır kesin Cholesky koşullu çekim (Waggoner-Zha):
            e_vec = np.zeros(n)
            for ii in range(n):
                is_known = (Y_cond is not None) and (not np.isnan(Y_cond[hh, ii]))
                if is_known:
                    y_tilde_i = Y_cond[hh, ii] - mu_f[hh, ii]
                    e_vec[ii] = y_tilde_i - yhat[ii]
                else:
                    cond_shift = -float(Atri[ii, :ii] @ e_vec[:ii]) if ii > 0 else 0.0
                    if ii == IDX_CORED and actual_cored is not None:
                        log_lik_cored[r, hh] = norm.logpdf(
                            actual_cored[hh], loc=mu_f[hh, ii] + yhat[ii] + cond_shift, scale=sd_vec[ii]
                        )
                    e_vec[ii] = cond_shift + sd_vec[ii] * rng.standard_normal()

            # CORED tahmin ayrıştırma bileşenleri (indirgenmiş form özdeşliği)
            dc_mean[r, hh] = mu_f[hh, IDX_CORED]
            dc_lags[r, hh] = lag_part[IDX_CORED]
            dc_fdem[r, hh] = C_exo[IDX_CORED, idx_fdem] * X_exo_f[hh, idx_fdem]
            dc_seas[r, hh] = float(C_exo[IDX_CORED, idx_s1 : idx_s3 + 1] @ X_exo_f[hh, idx_s1 : idx_s3 + 1])
            dc_pens[r, hh] = C_exo[IDX_CORED, PENS_EXO_IDX] * X_exo_f[hh, PENS_EXO_IDX]
            dc_contemp[r, hh] = -Atri[IDX_CORED, :IDX_CORED] * e_vec[:IDX_CORED]

            y_tilde_h = yhat + e_vec
            y_raw_h = mu_f[hh] + y_tilde_h
            draws_all[r, hh] = y_raw_h

            # Yapısal Cholesky değişken-bazlı kesin ayrıştırma (Villani ortalaması + eşanlı t + gecikmeli t-1..p)
            c_str_h = float(mu_f[hh, IDX_CORED] - float((a_contemp + phi_s_sum) @ mu_f[hh]))
            lag_contrib = sum(phi_s_lags[l - 1] * raw_hist[-l] for l in range(1, p + 1))
            sdc_const[r, hh] = c_str_h
            sdc_by_var[r, hh] = a_contemp * y_raw_h + lag_contrib
            sdc_pens[r, hh] = float(gamma_s[PENS_EXO_IDX] * X_exo_f[hh, PENS_EXO_IDX])
            sdc_fdem[r, hh] = float(gamma_s[idx_fdem] * X_exo_f[hh, idx_fdem])
            sdc_seas[r, hh] = float(gamma_s[idx_s1 : idx_s3 + 1] @ X_exo_f[hh, idx_s1 : idx_s3 + 1])

            hist = np.vstack([hist[1:], y_tilde_h[None, :]])
            raw_hist = np.vstack([raw_hist[1:], y_raw_h[None, :]])

    cored_draws = draws_all[:, :, IDX_CORED]
    ann_log = np.sum(cored_draws, axis=1)
    ann_comp = np.prod(1.0 + cored_draws, axis=1) - 1.0
    med_q = np.median(cored_draws, axis=0)

    decomp = {
        "villani_mean_yp": (100.0 * np.mean(dc_mean, axis=0)).tolist(),
        "lags_yp": (100.0 * np.mean(dc_lags, axis=0)).tolist(),
        "exo_fdem_yp": (100.0 * np.mean(dc_fdem, axis=0)).tolist(),
        "exo_seasonal_yp": (100.0 * np.mean(dc_seas, axis=0)).tolist(),
        "exo_pension_yp": (100.0 * np.mean(dc_pens, axis=0)).tolist(),
        "contemp_by_var_yp": {
            ENDO_NAMES[j]: (100.0 * np.mean(dc_contemp[:, :, j], axis=0)).tolist()
            for j in range(n - 1)
        },
        "contemp_total_yp": (100.0 * np.mean(np.sum(dc_contemp, axis=2), axis=0)).tolist(),
        "pred_mean_yp": (100.0 * np.mean(cored_draws, axis=0)).tolist(),
        "structural_cholesky": {
            "const_c_yp": (100.0 * np.mean(sdc_const, axis=0)).tolist(),
            "by_var_yp": {
                ENDO_NAMES[j]: (100.0 * np.mean(sdc_by_var[:, :, j], axis=0)).tolist()
                for j in range(n)
            },
            "exo_pension_yp": (100.0 * np.mean(sdc_pens, axis=0)).tolist(),
            "exo_fdem_yp": (100.0 * np.mean(sdc_fdem, axis=0)).tolist(),
            "exo_seasonal_yp": (100.0 * np.mean(sdc_seas, axis=0)).tolist(),
            "pred_mean_yp": (100.0 * np.mean(cored_draws, axis=0)).tolist(),
        },
    }

    res = {
        "q_med_pct": (100.0 * med_q).tolist(),
        "q_p05_pct": (100.0 * np.percentile(cored_draws, 5, axis=0)).tolist(),
        "q_p16_pct": (100.0 * np.percentile(cored_draws, 16, axis=0)).tolist(),
        "q_p84_pct": (100.0 * np.percentile(cored_draws, 84, axis=0)).tolist(),
        "q_p95_pct": (100.0 * np.percentile(cored_draws, 95, axis=0)).tolist(),
        "ann_log_med_pct": float(100.0 * np.median(ann_log)),
        "ann_comp_med_pct": float(100.0 * np.median(ann_comp)),
        "ann_comp_p05_pct": float(100.0 * np.percentile(ann_comp, 5)),
        "ann_comp_p16_pct": float(100.0 * np.percentile(ann_comp, 16)),
        "ann_comp_p84_pct": float(100.0 * np.percentile(ann_comp, 84)),
        "ann_comp_p95_pct": float(100.0 * np.percentile(ann_comp, 95)),
        "all_endo_q_med_pct": (100.0 * np.median(draws_all, axis=0)).tolist(),
        "decomposition": decomp,
    }

    if actual_cored is not None:
        err = actual_cored - med_q
        decomp["resid_vs_mean_yp"] = (100.0 * actual_cored - np.array(decomp["pred_mean_yp"])).tolist()
        lps = []
        for hh in range(H_f):
            v = log_lik_cored[:, hh]
            m_v = np.max(v)
            lps.append(float(m_v + np.log(np.mean(np.exp(v - m_v)))))
        res.update({
            "actual_q_pct": (100.0 * actual_cored).tolist(),
            "actual_ann_comp_pct": float(100.0 * (np.exp(np.sum(actual_cored)) - 1.0)),
            "err_q_yp": (100.0 * err).tolist(),
            "rmse_yp": float(100.0 * np.sqrt(np.mean(err ** 2))),
            "mae_yp": float(100.0 * np.mean(np.abs(err))),
            "me_bias_yp": float(100.0 * np.mean(err)),
            "log_score_mean": float(np.mean(lps)),
        })
    return res


def compute_historical_decomposition(
    posterior: dict,
    Y_all: np.ndarray,
    X_exo_all: np.ndarray,
    D_reg_all: np.ndarray,
    dates: list[str],
    p: int = 2,
    n_draws_hd: int = 1500,
) -> pd.DataFrame:
    """Kayıtlı posterior çekimleriyle CORED için kesin Tarihsel Ayrıştırma (Historical Decomposition, 2005Q4–2025Q4)."""
    B_all = posterior["B"].astype(np.float64)
    Atri_all = posterior["Atri"].astype(np.float64)
    Psi_all = posterior["Psi_mat"].astype(np.float64)

    R_tot, n, k = B_all.shape
    T_all = Y_all.shape[0]
    T = T_all - p
    k_lag = n * p
    X_exo = X_exo_all[p:, :]
    I_n = np.eye(n)

    draw_idx = np.linspace(0, R_tot - 1, min(n_draws_hd, R_tot), dtype=int)
    M_d = len(draw_idx)

    idx_fdem = EXO_NAMES.index("FDEM")
    idx_cov1 = EXO_NAMES.index("DUMCOV1")
    idx_cov4 = EXO_NAMES.index("DUMCOV4")
    idx_s1 = EXO_NAMES.index("S_Q1")
    idx_s3 = EXO_NAMES.index("S_Q3")

    acc_mean = np.zeros(T)
    acc_init = np.zeros(T)
    acc_fdem = np.zeros(T)
    acc_cov = np.zeros(T)
    acc_seas = np.zeros(T)
    acc_pens = np.zeros(T)
    acc_shocks = np.zeros((T, n))

    for r in draw_idx:
        B_lags = B_all[r, :, :k_lag]
        C_exo = B_all[r, :, k_lag:]
        Atri = Atri_all[r]
        Psi_mat = Psi_all[r]
        A0_inv = solve_triangular(Atri, I_n, lower=True)

        mu_all = D_reg_all @ Psi_mat.T
        Y_tilde_all = Y_all - mu_all
        Y_t = Y_tilde_all[p:, :]
        X_lags = build_lags_no_const(Y_tilde_all, p)
        E_t = Y_t - X_lags @ B_lags.T - X_exo @ C_exo.T
        Eps_t = E_t @ Atri.T

        def propagate_sequence(imp_seq: np.ndarray, init_state: np.ndarray | None = None) -> np.ndarray:
            out = np.zeros((T, n))
            hist = np.zeros((p, n)) if init_state is None else init_state.copy()
            for t in range(T):
                xl = np.concatenate([hist[-l] for l in range(1, p + 1)])
                yt = B_lags @ xl + imp_seq[t]
                out[t] = yt
                hist = np.vstack([hist[1:], yt[None, :]])
            return out[:, IDX_CORED]

        acc_mean += mu_all[p:, IDX_CORED]
        acc_init += propagate_sequence(np.zeros((T, n)), init_state=Y_tilde_all[:p, :])
        acc_fdem += propagate_sequence(np.outer(X_exo[:, idx_fdem], C_exo[:, idx_fdem]))
        cov_imp = X_exo[:, idx_cov1 : idx_cov4 + 1] @ C_exo[:, idx_cov1 : idx_cov4 + 1].T
        if DUM2023Q1_EXO_IDX < X_exo.shape[1]:
            cov_imp = cov_imp + np.outer(X_exo[:, DUM2023Q1_EXO_IDX], C_exo[:, DUM2023Q1_EXO_IDX])
        acc_cov += propagate_sequence(cov_imp)
        acc_seas += propagate_sequence(X_exo[:, idx_s1 : idx_s3 + 1] @ C_exo[:, idx_s1 : idx_s3 + 1].T)
        pens_imp = np.outer(X_exo[:, PENS_EXO_IDX], C_exo[:, PENS_EXO_IDX])
        if PENS_L1_EXO_IDX < X_exo.shape[1]:
            pens_imp = pens_imp + np.outer(X_exo[:, PENS_L1_EXO_IDX], C_exo[:, PENS_L1_EXO_IDX])
        acc_pens += propagate_sequence(pens_imp)

        for j in range(n):
            imp_j = np.outer(Eps_t[:, j], A0_inv[:, j])
            acc_shocks[:, j] += propagate_sequence(imp_j)

    scale = 100.0 / M_d
    df_hd = pd.DataFrame({
        "Çeyrek": [d.upper() for d in dates[p:]],
        "Gerçekleşen_CORED": 100.0 * Y_all[p:, IDX_CORED],
        "Villani_Ortalama": acc_mean * scale,
        "Baslangic_Kosulu": acc_init * scale,
        "Exo_FDEM": acc_fdem * scale,
        "Exo_COVID": acc_cov * scale,
        "Exo_Mevsimsellik": acc_seas * scale,
        "Exo_PENSION_BILL": acc_pens * scale,
    })
    for j, nm in enumerate(ENDO_NAMES):
        df_hd[f"Sok_{nm}"] = acc_shocks[:, j] * scale

    check_sum = df_hd.drop(columns=["Çeyrek", "Gerçekleşen_CORED"]).sum(axis=1)
    max_err = float(np.max(np.abs(df_hd["Gerçekleşen_CORED"] - check_sum)))
    if max_err > 1e-4:
        raise RuntimeError(f"Historical Decomposition toplam hatası yüksek: {max_err:.6f}")
    return df_hd


def compute_structural_historical_decomposition(
    posterior: dict,
    Y_all: np.ndarray,
    X_exo_all: np.ndarray,
    D_reg_all: np.ndarray,
    dates: list[str],
    p: int = 2,
    n_draws_hd: int = 1500,
) -> pd.DataFrame:
    """Yapısal Cholesky Formunda (eşanlı t + gecikmeli t-1..p + Villani ortalaması açılımlı) kesin Tarihsel Ayrıştırma."""
    B_all = posterior["B"].astype(np.float64)
    Atri_all = posterior["Atri"].astype(np.float64)
    Psi_all = posterior["Psi_mat"].astype(np.float64)

    R_tot, n, _ = B_all.shape
    T_all = Y_all.shape[0]
    T = T_all - p
    k_lag = n * p
    X_exo = X_exo_all[p:, :]
    draw_idx = np.linspace(0, R_tot - 1, min(n_draws_hd, R_tot), dtype=int)
    M_d = len(draw_idx)

    idx_fdem = EXO_NAMES.index("FDEM")
    idx_cov1 = EXO_NAMES.index("DUMCOV1")
    idx_cov4 = EXO_NAMES.index("DUMCOV4")
    idx_s1 = EXO_NAMES.index("S_Q1")
    idx_s3 = EXO_NAMES.index("S_Q3")

    acc_const = np.zeros(T)
    acc_by_var = np.zeros((T, n))
    acc_pens = np.zeros(T)
    acc_fdem = np.zeros(T)
    acc_cov = np.zeros(T)
    acc_seas = np.zeros(T)
    acc_resid = np.zeros(T)

    for r in draw_idx:
        Atri = Atri_all[r]
        Psi_mat = Psi_all[r]
        mu_all = D_reg_all @ Psi_mat.T
        B_str = Atri @ B_all[r]
        a_contemp = -Atri[IDX_CORED, :].copy()
        a_contemp[IDX_CORED] = 0.0
        phi_s_lags = [B_str[IDX_CORED, (l - 1) * n : l * n] for l in range(1, p + 1)]
        phi_s_sum = sum(phi_s_lags)
        gamma_s = B_str[IDX_CORED, k_lag:]

        mu_t = mu_all[p:, :]
        c_t = mu_t[:, IDX_CORED] - mu_t @ (a_contemp + phi_s_sum)
        by_var_t = Y_all[p:, :] * a_contemp[None, :]
        for l in range(1, p + 1):
            by_var_t += Y_all[p - l : T_all - l, :] * phi_s_lags[l - 1][None, :]

        pens_t = X_exo[:, PENS_EXO_IDX] * gamma_s[PENS_EXO_IDX]
        if PENS_L1_EXO_IDX < X_exo.shape[1]:
            pens_t = pens_t + X_exo[:, PENS_L1_EXO_IDX] * gamma_s[PENS_L1_EXO_IDX]
        fdem_t = X_exo[:, idx_fdem] * gamma_s[idx_fdem]
        cov_t = X_exo[:, idx_cov1 : idx_cov4 + 1] @ gamma_s[idx_cov1 : idx_cov4 + 1]
        if DUM2023Q1_EXO_IDX < X_exo.shape[1]:
            cov_t = cov_t + X_exo[:, DUM2023Q1_EXO_IDX] * gamma_s[DUM2023Q1_EXO_IDX]
        seas_t = X_exo[:, idx_s1 : idx_s3 + 1] @ gamma_s[idx_s1 : idx_s3 + 1]
        hat_t = c_t + np.sum(by_var_t, axis=1) + pens_t + fdem_t + cov_t + seas_t
        u_t = Y_all[p:, IDX_CORED] - hat_t

        acc_const += c_t
        acc_by_var += by_var_t
        acc_pens += pens_t
        acc_fdem += fdem_t
        acc_cov += cov_t
        acc_seas += seas_t
        acc_resid += u_t

    scale = 100.0 / M_d
    df_shd = pd.DataFrame({
        "Çeyrek": [d.upper() for d in dates[p:]],
        "Gerçekleşen_CORED": 100.0 * Y_all[p:, IDX_CORED],
        "Saf_Sabit_c": acc_const * scale,
        "Kur_BASKET": acc_by_var[:, ENDO_NAMES.index("BASKET")] * scale,
        "Ucret_WAGE": acc_by_var[:, ENDO_NAMES.index("WAGE")] * scale,
        "Hizmet_SERV": acc_by_var[:, ENDO_NAMES.index("SERV")] * scale,
        "TemelMal_BASICGOOD": acc_by_var[:, ENDO_NAMES.index("BASICGOOD")] * scale,
        "Gida_FOOD": acc_by_var[:, ENDO_NAMES.index("FOOD")] * scale,
        "Enerji_ENERGCPI": acc_by_var[:, ENDO_NAMES.index("ENERGCPI")] * scale,
        "Yonetilen_ADMPRIC": acc_by_var[:, ENDO_NAMES.index("ADMPRIC")] * scale,
        "Dis_Maliyet_OIL_IMPORT": (acc_by_var[:, ENDO_NAMES.index("OIL")] + acc_by_var[:, ENDO_NAMES.index("IMPORT")]) * scale,
        "Cikti_Acigi_OGAP": acc_by_var[:, ENDO_NAMES.index("OGAP")] * scale,
        "CORED_Ataleti": acc_by_var[:, IDX_CORED] * scale,
        "Emekli_PENSION": acc_pens * scale,
        "Exo_FDEM": acc_fdem * scale,
        "Exo_COVID": acc_cov * scale,
        "Exo_Mevsimsellik": acc_seas * scale,
        "Yapisal_Artik_u_CORED": acc_resid * scale,
    })
    check_sum = df_shd.drop(columns=["Çeyrek", "Gerçekleşen_CORED"]).sum(axis=1)
    max_err = float(np.max(np.abs(df_shd["Gerçekleşen_CORED"] - check_sum)))
    if max_err > 1e-4:
        raise RuntimeError(f"Yapısal HD toplam hatası yüksek: {max_err:.6f}")
    return df_shd
