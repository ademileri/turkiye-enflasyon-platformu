"""Nihai Villani (2009) Mean-Adjusted BVARX-SVO — Versiyon 2: Manşet Enflasyon (CPI) Modeli.

CORED (Versiyon 1) dosyalarına hiç dokunmadan, hedef değişken olarak mevsim arınmış
Manşet TÜFE (CPI, EVDS3 TP.TUKFIYARND.OKTG01) için bağımsız 11 değişkenli BVARX-SVO üretim motorudur.

Endojen Sıralama (n = 11, Saf Cholesky):
  OIL -> IMPORT -> BASKET -> OGAP -> WAGE -> ADMPRIC -> ENERGCPI -> FOOD -> BASICGOOD -> SERV -> CPI

Öne Çıkan Kalibrasyonlar:
  - Villani 2021Q4+ (R2) CPI dengesi: %4.25 ± %0.25 (%4.00 – %4.50) | WAGE R2: %5.00 [%4.80 – %5.20]
  - A0 CPI satırı sepet önseli: SERV %30–38, BASICGOOD %27–30, FOOD ~%25, ENERGCPI %10–15, ADMPRIC %10–13
  - PENSION kanalı: d_PENS(t) -> OGAP (serbest), FOOD/BASICGOOD/SERV (sıkı 0.08), CPI=0 | d_PENS(t-1) -> OGAP
  - OGAP Phillips Eğrisi Önseli: B[CPI, OGAP_{t-1}] ~ N(0.26, 0.045), B[SERV, OGAP_{t-1}] ~ N(0.22, 0.045)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bvarx_svo_core as core

PROJ_DIR = core.PROJ_DIR
DATA_DIR = core.DATA_DIR
OUT_DIR = PROJ_DIR / "outputs"
PLOT_DATA_DIR = OUT_DIR / "plot_data"

ENDO_COLS = ["OIL", "IMPORT", "BASKET", "OGAP_MVF_GENIS", "WAGE", "ADMPRIC", "ENERGCPI", "FOOD", "BASICGOOD", "SERV", "CPI"]
ENDO_NAMES = ["OIL", "IMPORT", "BASKET", "OGAP", "WAGE", "ADMPRIC", "ENERGCPI", "FOOD", "BASICGOOD", "SERV", "CPI"]
EXO_NAMES = list(core.EXO_NAMES)

IDX_OGAP = 3
IDX_WAGE = 4
IDX_ADMPRIC = 5
IDX_ENERGCPI = 6
IDX_FOOD = 7
IDX_BASICGOOD = 8
IDX_SERV = 9
IDX_CPI = 10

PENS_EXO_IDX = core.PENS_EXO_IDX
PENS_L1_EXO_IDX = core.PENS_L1_EXO_IDX
DUM2023Q1_EXO_IDX = core.DUM2023Q1_EXO_IDX
BREAK_QUARTER = core.BREAK_QUARTER
FINAL_HYPER = dict(core.FINAL_HYPER)

# A0 CPI satırı sepet ağırlığı önseli (not: A0[CPI, j] = -doğrudan_geçişkenlik)
# Dolaylı kanallar (ADM->ENE/FOOD/SERV, FOOD->BG/SERV) hesaba katılarak toplam h=0 hedeflerine hizalanmıştır:
#   SERV %30-38 | BASICGOOD %27-30 | FOOD ~%25 | ENERGCPI %10-15 | ADMPRIC %10-13
A0_CPI_PRIOR_MU = {
    2: 0.000,              # BASKET: eşanlı çifte-sayımı önleyip 4Ç~%36 / 8Ç~%41'e hizalar
    IDX_OGAP: -0.040,
    IDX_WAGE: 0.000,       # WAGE: FOOD/BG/SERV üzerine eşanlı çifte-sayımı önleyip 4Ç~%31-32'ye hizalar
    IDX_ADMPRIC: +0.050,   # ADMPRIC->ENE/FOOD/BG/SERV dolaylı çifte-sayımını dengeleyerek toplam h=0 ~%12-15'e hizalar
    IDX_ENERGCPI: -0.075,  # Dolaylı kanallarla toplam h=0 ~%12.5 (%10-15)
    IDX_FOOD: -0.140,      # FOOD->BG/SERV dolaylı kanallarıyla toplam h=0 ~%25.5 (~%25)
    IDX_BASICGOOD: -0.270, # BG->SERV dolaylı kanalıyla toplam h=0 ~%28.5 (%27-30)
    IDX_SERV: -0.335,      # Toplam h=0 ~%34 (%30-38)
}
A0_CPI_PRIOR_SD = {
    2: 0.015,
    IDX_OGAP: 0.030,
    IDX_WAGE: 0.015,
    IDX_ADMPRIC: 0.012,
    IDX_ENERGCPI: 0.015,
    IDX_FOOD: 0.015,
    IDX_BASICGOOD: 0.015,
    IDX_SERV: 0.030,
}

PENS_PRICE_PRIOR_SCALE = 0.08
OGAP_B0_CPI = 0.26
OGAP_B0_SERV = 0.22
OGAP_B0_SD = 0.045

TWO_REGIME_MASK = np.array([False, False, True, False, True, True, True, True, True, True, True], dtype=bool)
PSI0_FREE = np.array([
    0.0000,                  # OIL
    0.0060,                  # IMPORT
    0.0295, 0.0420,          # BASKET (R2 %4.20 [%3.9-%4.5])
    0.0000,                  # OGAP
    0.0410, 0.0500,          # WAGE (R2 %5.00 [%4.8-%5.2])
    0.0255, 0.0450,          # ADMPRIC (R2 %4.50 [%4.2-%4.8])
    0.0245, 0.0450,          # ENERGCPI
    0.0290, 0.0445,          # FOOD (R2 %4.45 [%4.2-%4.7])
    0.0200, 0.0380,          # BASICGOOD (R2 %3.80 [%3.45-%4.15])
    0.0230, 0.0445,          # SERV (R2 %4.45 [%4.2-%4.7])
    0.0240, 0.0425,          # CPI (R1 %2.40 -> R2 %4.25 [%4.00-%4.50])
])
PSI_SD_FREE = np.array([
    0.0050, 0.0050,
    0.0075, 0.0030,          # BASKET
    0.0010,                  # OGAP
    0.0050, 0.0020,          # WAGE R2 sıkı [%4.8-%5.2]
    0.0075, 0.0030,          # ADMPRIC
    0.0075, 0.0150,          # ENERGCPI
    0.0075, 0.0025,          # FOOD
    0.0075, 0.0035,          # BASICGOOD
    0.0075, 0.0025,          # SERV
    0.0050, 0.0025,          # CPI R2 sıkı [%4.00-%4.50]
])


def get_exo_mask() -> np.ndarray:
    mask = np.ones((len(ENDO_NAMES), len(EXO_NAMES)), dtype=bool)
    mask[:, PENS_EXO_IDX] = np.array(
        [i in (IDX_OGAP, IDX_FOOD, IDX_BASICGOOD, IDX_SERV) for i in range(len(ENDO_NAMES))], dtype=bool
    )
    mask[:, PENS_L1_EXO_IDX] = np.array([i == IDX_OGAP for i in range(len(ENDO_NAMES))], dtype=bool)
    mask[:, DUM2023Q1_EXO_IDX] = True
    return mask


def load_cpi_dataset(end_date: str | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """2005Q2–2026Q4 aralığında 11 değişkenli Manşet CPI veri setini yükler."""
    sub, _, X_exo, D_reg = core.load_final_dataset(end_date=end_date)
    Y_cpi = sub[ENDO_COLS].to_numpy(float)
    if not np.all(np.isfinite(Y_cpi)):
        raise ValueError("CPI veri setinde eksik/NaN gözlem tespit edildi!")
    return sub, Y_cpi, X_exo, D_reg


def alp_tri_cs_svo_cpi(E: np.ndarray, h: np.ndarray, o_mat: np.ndarray, Valp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    _, n = E.shape
    Atri = np.eye(n)
    cnt = 0
    for ii in range(1, n):
        X_a = -E[:, :ii]
        w = np.exp(-h[:, ii]) / (o_mat[:, ii] ** 2)
        Xw = X_a.T * w[None, :]
        v_p = Valp[cnt : cnt + ii].copy()
        m_p = np.zeros(ii)
        if ii == IDX_CPI:
            for j, mu_neg in A0_CPI_PRIOR_MU.items():
                m_p[j] = mu_neg
                v_p[j] = A0_CPI_PRIOR_SD[j] ** 2
        iV = np.diag(1.0 / v_p)
        K = 0.5 * ((iV + Xw @ X_a) + (iV + Xw @ X_a).T)
        c, low = cho_factor(K, lower=True)
        a_hat = cho_solve((c, low), iV @ m_p + Xw @ E[:, ii])
        Atri[ii, :ii] = a_hat + solve_triangular(c.T, rng.standard_normal(ii), lower=False)
        cnt += ii
    return Atri


def fit_villani_bvarx_svo_cpi(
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
    """11 Değişkenli Manşet CPI Villani Mean-Adjusted BVARX-SVO Gibbs Sampler."""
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
            M_sel[ii, col] = 1.0; psi_map.append((ii, "R1")); col += 1
            M_sel[n + ii, col] = 1.0; psi_map.append((ii, "R2")); col += 1
        else:
            M_sel[ii, col] = 1.0; M_sel[n + ii, col] = 1.0; psi_map.append((ii, "SINGLE")); col += 1

    iOmega_psi0 = np.diag(1.0 / (PSI_SD_FREE ** 2))
    iOmega_psi0_psi0 = iOmega_psi0 @ PSI0_FREE

    sig2_ar = core.resid_var_ar4(Y_all)
    X_exo = X_exo_all[p:, :]
    var_exo = np.var(X_exo, axis=0, ddof=1)

    V_lag = np.zeros((n, k_lag))
    for ii in range(n):
        for j in range(k_lag):
            l = j // n + 1; v_idx = j % n
            if v_idx == ii:
                V_lag[ii, j] = (lam1 / (l ** lam3)) ** 2
            else:
                V_lag[ii, j] = (sig2_ar[ii] / sig2_ar[v_idx]) * ((lam1 * lam2 / (l ** lam3)) ** 2)

    V_exo = np.array([[10.0 * sig2_ar[ii] / max(var_exo[j], 1e-6) for j in range(m_exo)] for ii in range(n)])
    for idx_p in (IDX_FOOD, IDX_BASICGOOD, IDX_SERV):
        V_exo[idx_p, PENS_EXO_IDX] = PENS_PRICE_PRIOR_SCALE * sig2_ar[idx_p] / max(var_exo[PENS_EXO_IDX], 1e-6)

    B0_prior = np.zeros((n, k))
    B0_prior[IDX_CPI, IDX_OGAP] = OGAP_B0_CPI
    B0_prior[IDX_SERV, IDX_OGAP] = OGAP_B0_SERV
    V_lag[IDX_CPI, IDX_OGAP] = OGAP_B0_SD ** 2
    # BASKET & WAGE CPI gecikme büzüştürmesi (BASKET 8Ç~%41, WAGE 4Ç~%31-32)
    B0_prior[IDX_CPI, 2] = 0.030
    V_lag[IDX_CPI, 2] = 0.025 ** 2
    B0_prior[IDX_CPI, IDX_WAGE] = 0.000
    V_lag[IDX_CPI, IDX_WAGE] = 0.018 ** 2
    B0_prior[IDX_CPI, n + IDX_WAGE] = 0.000
    V_lag[IDX_CPI, n + IDX_WAGE] = 0.015 ** 2
    V_lag[IDX_SERV, IDX_OGAP] = OGAP_B0_SD ** 2

    free_cols = [np.array(list(range(k_lag)) + [k_lag + j for j in range(m_exo) if exo_mask[ii, j]], dtype=int) for ii in range(n)]
    hyper = {
        "nuh": np.full(n, 3.0), "Sh": np.full(n, 0.10),
        "phi0": np.full(n, 0.95), "Vphi": np.full(n, 0.05 ** 2),
        "mu0": np.zeros(n), "Vmu": np.full(n, 100.0),
    }
    Valp = np.ones(n * (n - 1) // 2)

    psi_free = PSI0_FREE.copy()
    Psi_mat = (M_sel @ psi_free).reshape((2, n)).T
    Y_tilde_all = Y_all - D_reg_all @ Psi_mat.T
    Y_t = Y_tilde_all[p:, :]; X_t = np.hstack([core.build_lags_no_const(Y_tilde_all, p), X_exo])

    B = np.zeros((n, k))
    for ii in range(n):
        fc = free_cols[ii]; Xi = X_t[:, fc]
        B[ii, fc] = np.linalg.solve(Xi.T @ Xi + 0.01 * np.eye(len(fc)), Xi.T @ Y_t[:, ii])
    U = Y_t - X_t @ B.T
    Atri = np.eye(n)
    mu_h = np.log(np.maximum(np.var(U, axis=0), 1e-8))
    h = np.tile(mu_h[None, :], (T, 1))
    o_mat = np.ones((T, n)); p_out = np.full(n, 0.05)
    sig2_h = 1.0 / rng.gamma(hyper["nuh"], 1.0 / hyper["Sh"])
    phi = np.minimum(hyper["phi0"] + np.sqrt(hyper["Vphi"]) * rng.standard_normal(n), 0.99)

    Y_raw = Y_all[p:, :]
    Y_raw_lags = [Y_all[p - l : T_all - l, :] for l in range(1, p + 1)]
    D_cur = D_reg_all[p:, :]
    D_lags = [D_reg_all[p - l : T_all - l, :] for l in range(1, p + 1)]
    I_n = np.eye(n)

    irf_pens_draws = np.zeros((nsim, H + 1, n))
    psi_draws = np.zeros((nsim, n_free_psi))
    stable_flags = np.zeros(nsim, dtype=bool)
    cum_c_chol = np.zeros((nsim, H + 1, n))
    cum_o_chol = np.zeros((nsim, H + 1, n))
    fevd_draws = np.zeros((nsim, H + 1, n))

    post_B = np.zeros((nsim, n, k), dtype=np.float32) if save_posterior else None
    post_Atri = np.zeros((nsim, n, n), dtype=np.float32) if save_posterior else None
    post_Psi = np.zeros((nsim, n, 2), dtype=np.float32) if save_posterior else None
    post_h_last = np.zeros((nsim, n), dtype=np.float32) if save_posterior else None
    post_mu_h = np.zeros((nsim, n), dtype=np.float32) if save_posterior else None
    post_phi = np.zeros((nsim, n), dtype=np.float32) if save_posterior else None
    post_sig2_h = np.zeros((nsim, n), dtype=np.float32) if save_posterior else None

    for isim in range(nsim + burnin):
        Y_tilde_all = Y_all - D_reg_all @ Psi_mat.T
        Y_t = Y_tilde_all[p:, :]; X_t = np.hstack([core.build_lags_no_const(Y_tilde_all, p), X_exo])
        XB = X_t @ B.T; Ytilde_rot = Y_t @ Atri.T
        inv_var_eff = np.exp(-h) / (o_mat ** 2)

        for ii in range(n):
            fc = free_cols[ii]; Xi = X_t[:, fc]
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
            B[ii, :] = 0.0; B[ii, fc] = b_draw
            XB[:, ii] = Xi @ b_draw

        B_list = [B[:, (l - 1) * n : l * n] for l in range(1, p + 1)]
        C_exo = B[:, k_lag:]
        Z_mat = Y_raw - X_exo @ C_exo.T
        for l in range(p):
            Z_mat = Z_mat - Y_raw_lags[l] @ B_list[l].T
        Z_rot = Z_mat @ Atri.T
        A0_B_list = [Atri @ Bl for Bl in B_list]
        K_psi = iOmega_psi0.copy(); rhs_psi = iOmega_psi0_psi0.copy()
        for t in range(T):
            U0 = D_cur[t, 0] * Atri; U1 = D_cur[t, 1] * Atri
            for l in range(p):
                U0 = U0 - D_lags[l][t, 0] * A0_B_list[l]
                U1 = U1 - D_lags[l][t, 1] * A0_B_list[l]
            Ut_full = np.hstack([U0, U1]) @ M_sel
            Ut_w = Ut_full.T * inv_var_eff[t][None, :]
            K_psi += Ut_w @ Ut_full; rhs_psi += Ut_w @ Z_rot[t]
        K_psi = 0.5 * (K_psi + K_psi.T)
        c_p, low_p = cho_factor(K_psi, lower=True)
        psi_free = cho_solve((c_p, low_p), rhs_psi) + solve_triangular(c_p.T, rng.standard_normal(n_free_psi), lower=False)
        Psi_mat = (M_sel @ psi_free).reshape((2, n)).T

        Y_tilde_all = Y_all - D_reg_all @ Psi_mat.T
        Y_t = Y_tilde_all[p:, :]; X_t = np.hstack([core.build_lags_no_const(Y_tilde_all, p), X_exo])
        E = Y_t - X_t @ B.T
        Atri = alp_tri_cs_svo_cpi(E, h, o_mat, Valp, rng)
        E_stru = E @ Atri.T
        o_mat, p_out = core.sample_outliers_ccmm(E_stru, h, p_out, rng, a_o=1.0, b_o=15.0)
        E_adj = E_stru / o_mat
        for ii in range(n):
            h[:, ii] = core.ksc_ar1_mean(np.log(E_adj[:, ii] ** 2 + 1e-4), h[:, ii], mu_h[ii], phi[ii], sig2_h[ii], rng)
        mu_h, phi, sig2_h = core.sv_params(h, mu_h, phi, hyper, rng)

        if isim >= burnin:
            r = isim - burnin
            psi_draws[r] = psi_free
            B_lags = B[:, :k_lag]
            stable_flags[r] = np.max(np.abs(np.linalg.eigvals(core.build_companion(B_lags, n, p)))) < 1.0
            irf_pens_draws[r] = core.compute_var_irf_2step(B_lags, B[:, k_lag + PENS_EXO_IDX], B[:, k_lag + PENS_L1_EXO_IDX], n, p, H)
            A0_inv = solve_triangular(Atri, I_n, lower=True)
            P_chol = A0_inv * np.exp(0.5 * np.mean(h, axis=0))[None, :]
            Th = np.einsum("hij,jk->hik", core.compute_ma_matrices(B_lags, n, p, H), P_chol)
            Th_c = Th[:, IDX_CPI, :]
            cum_c_chol[r] = np.cumsum(Th_c, axis=0)
            cum_o_chol[r] = np.cumsum(np.diagonal(Th, axis1=1, axis2=2), axis=0)
            fevd_num = np.cumsum(Th_c ** 2, axis=0)
            fevd_draws[r] = fevd_num / np.maximum(np.sum(fevd_num, axis=1, keepdims=True), 1e-15)
            if save_posterior:
                post_B[r] = B; post_Atri[r] = Atri; post_Psi[r] = Psi_mat
                post_h_last[r] = h[-1]; post_mu_h[r] = mu_h; post_phi[r] = phi; post_sig2_h[r] = sig2_h

    use = stable_flags if np.mean(stable_flags) >= 0.5 else np.ones(nsim, dtype=bool)
    irf_u = irf_pens_draws[use]
    cum_u = np.cumsum(irf_u, axis=1)
    cc, co = cum_c_chol[use], cum_o_chol[use]

    pt_med, pt_p16, pt_p84, pt_ppos = np.zeros((H + 1, n)), np.zeros((H + 1, n)), np.zeros((H + 1, n)), np.zeros((H + 1, n))
    for hh in range(H + 1):
        for jj in range(n):
            v = co[:, hh, jj] > 1e-4
            if np.sum(v) > 50:
                rat = 100.0 * (cc[v, hh, jj] / co[v, hh, jj])
                pt_med[hh, jj] = float(np.median(rat))
                pt_p16[hh, jj] = float(np.percentile(rat, 16))
                pt_p84[hh, jj] = float(np.percentile(rat, 84))
                pt_ppos[hh, jj] = float(np.mean(rat > 0))

    psi_u = psi_draws[use]
    psi_summary = [
        {
            "var_idx": v_i, "var_name": ENDO_NAMES[v_i], "regime": r_lbl,
            "prior_pct": 100.0 * float(PSI0_FREE[k_i]), "prior_sd_pct": 100.0 * float(PSI_SD_FREE[k_i]),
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
        "irf_q_med": np.median(irf_u, axis=0).tolist(),
        "irf_q_p16": np.percentile(irf_u, 16, axis=0).tolist(),
        "irf_q_p84": np.percentile(irf_u, 84, axis=0).tolist(),
        "irf_cum_med": np.median(cum_u, axis=0).tolist(),
        "irf_cum_p05": np.percentile(cum_u, 5, axis=0).tolist(),
        "irf_cum_p16": np.percentile(cum_u, 16, axis=0).tolist(),
        "irf_cum_p84": np.percentile(cum_u, 84, axis=0).tolist(),
        "irf_cum_p95": np.percentile(cum_u, 95, axis=0).tolist(),
        "cpi_prob_pos_cum": np.mean(cum_u[:, :, IDX_CPI] > 0, axis=0).tolist(),
        "serv_prob_pos_cum": np.mean(cum_u[:, :, IDX_SERV] > 0, axis=0).tolist(),
        "passthrough": {
            "pt_med_pct": pt_med.tolist(), "pt_p16_pct": pt_p16.tolist(),
            "pt_p84_pct": pt_p84.tolist(), "pt_prob_pos": pt_ppos.tolist(),
        },
        "fevd_cpi_med_pct": (100.0 * np.median(fevd_draws[use], axis=0)).tolist(),
    }

    posterior = None
    if save_posterior:
        posterior = {
            "B": post_B[use], "Atri": post_Atri[use], "Psi_mat": post_Psi[use],
            "h_last": post_h_last[use], "mu_h": post_mu_h[use], "phi": post_phi[use], "sig2_h": post_sig2_h[use],
            "Y_last_p": Y_all[-p:].astype(np.float64), "D_last_p": D_reg_all[-p:].astype(np.float64),
            "last_pens_dev": np.array([float(X_exo_all[-1, PENS_EXO_IDX])], dtype=np.float64),
        }
    return summary, posterior


def compute_cpi_historical_decomposition(
    posterior: dict, Y_all: np.ndarray, X_exo_all: np.ndarray, D_reg_all: np.ndarray, dates: list[str], p: int = 2, n_draws_hd: int = 1200
) -> pd.DataFrame:
    """CPI için Yapısal Şok-Bazlı Tarihsel Ayrıştırma."""
    df_hd = core.compute_historical_decomposition(posterior, Y_all, X_exo_all, D_reg_all, dates, p=p, n_draws_hd=n_draws_hd)
    return df_hd.rename(columns={"Gerçekleşen_CORED": "Gerçekleşen_CPI", "Sok_CORED": "Sok_CPI"})


def compute_cpi_structural_hd(
    posterior: dict, Y_all: np.ndarray, X_exo_all: np.ndarray, D_reg_all: np.ndarray, dates: list[str], p: int = 2, n_draws_hd: int = 1200
) -> pd.DataFrame:
    """CPI için Yapısal Cholesky Değişken-Bazlı (Villani açılımlı) Tarihsel Ayrıştırma."""
    df_shd = core.compute_structural_historical_decomposition(posterior, Y_all, X_exo_all, D_reg_all, dates, p=p, n_draws_hd=n_draws_hd)
    return df_shd.rename(columns={
        "Gerçekleşen_CORED": "Gerçekleşen_CPI",
        "CORED_Ataleti": "CPI_Ataleti",
        "Yapisal_Artik_u_CORED": "Yapisal_Artik_u_CPI",
    })


def simulate_bvar_cpi_conditional(
    posterior: dict,
    df_cond: pd.DataFrame,
    index_pension: bool = True,
    default_fdem: float = 0.00534,
    p: int = 2,
    seed: int = 2026,
) -> dict:
    """CPI (Versiyon 2) için Waggoner-Zha kesin Cholesky koşullu + 6A CPI endeksli PENSION + tarihsel ortalama FDEM simülasyonu."""
    rng = np.random.default_rng(seed)
    B_all = posterior["B"].astype(np.float64)
    Atri_all = posterior["Atri"].astype(np.float64)
    Psi_all = posterior["Psi_mat"].astype(np.float64)
    h_last = posterior["h_last"].astype(np.float64)
    mu_h = posterior["mu_h"].astype(np.float64)
    phi = posterior["phi"].astype(np.float64)
    sig2_h = posterior["sig2_h"].astype(np.float64)
    Y_last_p = posterior["Y_last_p"].astype(np.float64)
    D_last_p = posterior["D_last_p"].astype(np.float64)

    quarters = df_cond["Donem"].astype(str).str.upper().tolist()
    Y_cond = df_cond[ENDO_NAMES].to_numpy(float)

    if "FDEM" in df_cond.columns:
        fdem_raw = pd.to_numeric(df_cond["FDEM"], errors="coerce").to_numpy(float)
        fdem_vec = np.where(np.isfinite(fdem_raw), fdem_raw, float(default_fdem))
    else:
        fdem_vec = np.full(len(quarters), float(default_fdem), dtype=float)

    if "PENSION" in df_cond.columns:
        pens_cond = pd.to_numeric(df_cond["PENSION"], errors="coerce").to_numpy(float)
    else:
        pens_cond = np.full(len(quarters), np.nan, dtype=float)

    R, n, _ = B_all.shape
    H_f = len(quarters)
    idx_fdem = EXO_NAMES.index("FDEM")
    idx_sq1, idx_sq2, idx_sq3 = EXO_NAMES.index("S_Q1"), EXO_NAMES.index("S_Q2"), EXO_NAMES.index("S_Q3")
    k_exo = len(EXO_NAMES)
    n_lags = n * p
    init_pens_dev = float(posterior["last_pens_dev"][0]) if "last_pens_dev" in posterior else (0.005 - core.PENSION_EQ_MEAN_R2)

    Y_sim = np.zeros((R, H_f, n))
    PENS_sim = np.zeros((R, H_f))
    dc_const = np.zeros((R, H_f))
    dc_by_var = np.zeros((R, H_f, n))
    dc_pens = np.zeros((R, H_f))
    dc_fdem = np.zeros((R, H_f))
    dc_seas = np.zeros((R, H_f))
    D_r2 = np.array([0.0, 1.0])

    for r in range(R):
        B = B_all[r]; A_0 = Atri_all[r]; Psi = Psi_all[r]; mu_r2 = Psi @ D_r2
        B_str = A_0 @ B
        a_contemp = -A_0[IDX_CPI, :].copy(); a_contemp[IDX_CPI] = 0.0
        phi1_s = B_str[IDX_CPI, :n]; phi2_s = B_str[IDX_CPI, n : 2 * n]; gamma_s = B_str[IDX_CPI, n_lags:]
        c_str = float(mu_r2[IDX_CPI] - float((a_contemp + phi1_s + phi2_s) @ mu_r2))

        Y_hist = [Y_last_p[i].copy() for i in range(p)]
        Y_tilde_hist = [Y_last_p[i] - Psi @ D_last_p[i] for i in range(p)]
        h_cur = h_last[r].copy()
        sig_h = np.sqrt(np.maximum(sig2_h[r], 1e-10))
        prev_pens_dev = init_pens_dev

        for hh, q in enumerate(quarters):
            q_low = q.lower()
            x_exo = np.zeros(k_exo)
            x_exo[idx_fdem] = fdem_vec[hh] - core.FDEM_EQ_MEAN
            x_exo[idx_sq1] = (1.0 if q_low.endswith("q1") else 0.0) - 0.25
            x_exo[idx_sq2] = (1.0 if q_low.endswith("q2") else 0.0) - 0.25
            x_exo[idx_sq3] = (1.0 if q_low.endswith("q3") else 0.0) - 0.25

            is_hike_q = q_low.endswith("q1") or q_low.endswith("q3")
            infl_6m = (
                max(float((1.0 + Y_hist[-1][IDX_CPI]) * (1.0 + Y_hist[-2][IDX_CPI]) - 1.0), 0.0)
                if is_hike_q
                else 0.0
            )
            if np.isfinite(pens_cond[hh]):
                p_val = float(pens_cond[hh])
                x_exo[PENS_EXO_IDX] = p_val - infl_6m
                PENS_sim[r, hh] = p_val
            elif index_pension and is_hike_q:
                x_exo[PENS_EXO_IDX] = 0.0
                PENS_sim[r, hh] = infl_6m
            else:
                x_exo[PENS_EXO_IDX] = 0.0 - infl_6m
                PENS_sim[r, hh] = 0.0

            x_exo[PENS_L1_EXO_IDX] = prev_pens_dev
            x_exo[DUM2023Q1_EXO_IDX] = 0.0
            prev_pens_dev = x_exo[PENS_EXO_IDX]

            lags = np.concatenate([Y_tilde_hist[-l] for l in range(1, p + 1)])
            yhat_tilde = B @ np.concatenate([lags, x_exo])

            h_cur = np.clip(mu_h[r] + phi[r] * (h_cur - mu_h[r]) + sig_h * rng.standard_normal(n), -12.0, 2.0)
            sd_vec = np.exp(0.5 * h_cur)

            e_vec = np.zeros(n)
            for ii in range(n):
                if not np.isnan(Y_cond[hh, ii]):
                    e_vec[ii] = (Y_cond[hh, ii] - mu_r2[ii]) - yhat_tilde[ii]
                else:
                    cond_shift = -float(A_0[ii, :ii] @ e_vec[:ii]) if ii > 0 else 0.0
                    e_vec[ii] = cond_shift + sd_vec[ii] * rng.standard_normal()

            y_tilde_new = yhat_tilde + e_vec
            y_new = mu_r2 + y_tilde_new

            dc_const[r, hh] = 100.0 * c_str
            dc_by_var[r, hh] = 100.0 * (a_contemp * y_new + phi1_s * Y_hist[-1] + phi2_s * Y_hist[-2])
            dc_pens[r, hh] = 100.0 * float(gamma_s[PENS_EXO_IDX] * x_exo[PENS_EXO_IDX])
            dc_fdem[r, hh] = 100.0 * float(gamma_s[idx_fdem] * x_exo[idx_fdem])
            dc_seas[r, hh] = 100.0 * float(gamma_s[idx_sq1] * x_exo[idx_sq1] + gamma_s[idx_sq2] * x_exo[idx_sq2] + gamma_s[idx_sq3] * x_exo[idx_sq3])

            Y_sim[r, hh] = y_new
            Y_hist.append(y_new)
            Y_tilde_hist.append(y_tilde_new)

    cpi_draws = Y_sim[:, :, IDX_CPI]
    all_endo_rows = []
    for j, vname in enumerate(ENDO_NAMES):
        v_d = 100.0 * Y_sim[:, :, j]
        for hh, q in enumerate(quarters):
            all_endo_rows.append({
                "Degisken": vname, "Donem": q,
                "Med_pct": float(np.median(v_d[:, hh])),
                "P16_pct": float(np.percentile(v_d[:, hh], 16)),
                "P84_pct": float(np.percentile(v_d[:, hh], 84)),
                "P05_pct": float(np.percentile(v_d[:, hh], 5)),
                "P95_pct": float(np.percentile(v_d[:, hh], 95)),
            })

    decomp_df = pd.DataFrame({
        "Donem": quarters,
        "CPI_Mean_pct": 100.0 * np.mean(cpi_draws, axis=0),
        "CPI_Med_pct": 100.0 * np.median(cpi_draws, axis=0),
        "Saf_Sabit_c": np.mean(dc_const, axis=0),
        "CPI_Ataleti": np.mean(dc_by_var[:, :, IDX_CPI], axis=0),
        "Kur_BASKET": np.mean(dc_by_var[:, :, 2], axis=0),
        "Ucret_WAGE": np.mean(dc_by_var[:, :, IDX_WAGE], axis=0),
        "Hizmet_SERV": np.mean(dc_by_var[:, :, IDX_SERV], axis=0),
        "TemelMal_BASICGOOD": np.mean(dc_by_var[:, :, IDX_BASICGOOD], axis=0),
        "Gida_FOOD": np.mean(dc_by_var[:, :, IDX_FOOD], axis=0),
        "Enerji_ve_Yonetilen": np.mean(dc_by_var[:, :, IDX_ENERGCPI] + dc_by_var[:, :, IDX_ADMPRIC], axis=0),
        "Dis_Maliyet_ve_OGAP": np.mean(dc_by_var[:, :, 0] + dc_by_var[:, :, 1] + dc_by_var[:, :, IDX_OGAP], axis=0),
        "Emekli_PENSION": np.mean(dc_pens, axis=0),
        "FDEM_ve_Mevsimsellik": np.mean(dc_fdem + dc_seas, axis=0),
    })

    years = sorted(list({q[:4] for q in quarters}))
    ann_summary = []
    for yr in years:
        idxs = [i for i, q in enumerate(quarters) if q.startswith(yr)]
        ann_d = np.prod(1.0 + cpi_draws[:, idxs], axis=1) - 1.0
        ann_summary.append({
            "Yil": int(yr),
            "Medyan_pct": float(100.0 * np.median(ann_d)),
            "P16_pct": float(100.0 * np.percentile(ann_d, 16)),
            "P84_pct": float(100.0 * np.percentile(ann_d, 84)),
            "P05_pct": float(100.0 * np.percentile(ann_d, 5)),
            "P95_pct": float(100.0 * np.percentile(ann_d, 95)),
        })

    q_df = pd.DataFrame({
        "Donem": quarters,
        "CPI_Med_pct": 100.0 * np.median(cpi_draws, axis=0),
        "CPI_P16_pct": 100.0 * np.percentile(cpi_draws, 16, axis=0),
        "CPI_P84_pct": 100.0 * np.percentile(cpi_draws, 84, axis=0),
        "CPI_P05_pct": 100.0 * np.percentile(cpi_draws, 5, axis=0),
        "CPI_P95_pct": 100.0 * np.percentile(cpi_draws, 95, axis=0),
        "PENSION_Implied_Med_pct": 100.0 * np.median(PENS_sim, axis=0),
        "FDEM_Used_pct": 100.0 * fdem_vec,
    })

    return {"quarterly": q_df, "annual": pd.DataFrame(ann_summary), "all_endo": pd.DataFrame(all_endo_rows), "decomp": decomp_df}
