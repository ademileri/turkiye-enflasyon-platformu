"""Nihai Alternatif Model — 3 Bileşeni Ortogonalize (ENERGCPI + FOOD + SERV) Seçici TVP-Phillips Eğrisi (TVP-PC-SV).

Metodoloji (Frisch-Waugh-Lovell İki Aşamalı Ortogonalizasyon + Kara, Öğünç & Sarıkaya 2017 Seçici TVP + KSC SV):
  Aşama 1 (Üst-Akım Makro Ortogonalizasyonu):
    ENERGCPI_t, FOOD_t ve SERV_t, saf üst-akım makro değişkenler
    (OIL, IMPORT, BASKET, BASKET_L1, OGAP_L1, WAGE, ADMPRIC, d_PENSION_BILL_RAW, FDEM, DUMCOV1..4, S_Q1..S_Q3)
    üzerine OLS ile fit edilir (2025 OOS testinde YALNIZCA <= 2024Q4 üzerinde!).
    Artıklar (u_ENERGCPI, u_FOOD, u_SERV), makro değişkenlerden tamamen arındırılmış saf alt-bileşen şoklarıdır.

  Aşama 2 (Seçici TVP-Phillips Eğrisi + Stokastik Oynaklık):
    CORED_t = X_tvp,t' * theta_t + Z_fix,t' * gamma + eps_t,   eps_t ~ N(0, exp(h_t))
    theta_t = theta_{t-1} + eta_t,                              eta_t ~ N(0, diag(Q))
    h_t     = mu_h + phi_h * (h_{t-1} - mu_h) + xi_t,           xi_t  ~ N(0, sig2_h)

    TVP Bloğu (6 yapısal parametre): CONST, CORED_L1, OGAP_L1, BASKET, WAGE, d_PENSION_BILL_RAW
    Sabit Blok (hafif ridge prior):  BASKET_L1, ADMPRIC, OIL, IMPORT, u_ENERGCPI, u_FOOD, u_FOOD_L1, u_SERV,
                                     FDEM, DUMCOV1..4, S_Q1..S_Q3

  Özellikler:
    - Carter-Kohn FFBS + GLS + Kim-Shephard-Chib (1998) 7-bileşenli Stokastik Oynaklık Gibbs örnekleyicisi
    - Kesin Tarihsel Ayrıştırma (Historical Decomposition, 2006Q2–2025Q4)
    - Dinamik Koşullu Tahmin + Otomatik Tahmin Ayrıştırması (Forecast Decomposition)
    - <1 sn senaryo tahmini için posterior (.npz) kaydetme ve yükleme
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.stats import norm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bvarx_svo_core as bvar_m

ROOT = Path("/Users/ademileri/Desktop/database")
PROJ_DIR = ROOT / "enflasyon ve emekli ücret artışı"
OUT_DIR = PROJ_DIR / "outputs"
PLOT_DATA_DIR = OUT_DIR / "plot_data"

BASE_CTRLS = ["FDEM", "DUMCOV1", "DUMCOV2", "DUMCOV3", "DUMCOV4", "S_Q1", "S_Q2", "S_Q3"]
MACRO_STAGE1 = ["OIL", "IMPORT", "BASKET", "BASKET_L1", "OGAP_L1", "WAGE", "ADMPRIC", "d_PENSION_BILL_RAW"] + BASE_CTRLS
ORTHO_TARGETS = ["ENERGCPI", "FOOD", "SERV"]

X_TVP_COLS = ["CONST", "CORED_L1", "OGAP_L1", "BASKET", "WAGE", "d_PENSION_BILL_RAW"]
Z_FIX_COLS = ["BASKET_L1", "ADMPRIC", "OIL", "IMPORT", "u_ENERGCPI", "u_FOOD", "u_FOOD_L1", "u_SERV"] + BASE_CTRLS

DECOMP_GROUPS = [
    ("Sabit_ve_Atalet", "Sabit + Atalet (CORED_L1)"),
    ("Kur_BASKET", "Kur (BASKET t + t-1)"),
    ("Ucret_WAGE", "Ücret (WAGE)"),
    ("Cikti_Acigi_OGAP", "Çıktı Açığı (OGAP_L1)"),
    ("Yonetilen_ADMPRIC", "Yönetilen Fiyatlar (ADMPRIC)"),
    ("Dis_Maliyet_OIL_IMPORT", "Dış Maliyet (OIL + IMPORT)"),
    ("Emekli_PENSION", "Emekli Ödemeleri (PENSION_BILL)"),
    ("Saf_u_ENERGCPI", "Saf Enerji Şoku (u_ENERGCPI)"),
    ("Saf_u_FOOD", "Saf Gıda Şoku (u_FOOD t+t-1)"),
    ("Saf_u_SERV", "Saf Hizmet Şoku (u_SERV)"),
    ("Diger_Kontroller", "Dış Talep + COVID + Mevsimsellik"),
]


def prepare_tvp_dataframe() -> pd.DataFrame:
    """Nihai BVAR veri setinden TVP-Phillips Eğrisi için 2006Q2–2025Q4 çalışma tablosunu hazırlar."""
    sub, _, _, _ = bvar_m.load_final_dataset()
    sub["OGAP"] = sub["OGAP_MVF_GENIS"]
    sub["CONST"] = 1.0
    sub["CORED_L1"] = sub["CORED"].shift(1)
    sub["OGAP_L1"] = sub["OGAP"].shift(1)
    sub["BASKET_L1"] = sub["BASKET"].shift(1)
    df = sub[sub["date"] >= "2006q2"].reset_index(drop=True)
    df["date_str"] = df["date"].astype(str).str.upper()
    return df


def fit_stage1_orthogonalization(
    df: pd.DataFrame,
    fit_mask: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Aşama 1: ENERGCPI, FOOD ve SERV'i saf makro değişkenler üzerine fit edip katsayı, artık ve R² döndürür."""
    X_m = np.column_stack([np.ones(len(df)), df[MACRO_STAGE1].to_numpy(float)])
    Xf = X_m[fit_mask]

    betas: dict[str, np.ndarray] = {}
    resids: dict[str, np.ndarray] = {}
    r2s: dict[str, float] = {}
    for col in ORTHO_TARGETS:
        y_c = df[col].to_numpy(float)
        b_c, *_ = np.linalg.lstsq(Xf, y_c[fit_mask], rcond=None)
        u_c = y_c - X_m @ b_c
        ss_res = float(np.sum(u_c[fit_mask] ** 2))
        ss_tot = float(np.sum((y_c[fit_mask] - np.mean(y_c[fit_mask])) ** 2))
        betas[col] = b_c
        resids[col] = u_c
        r2s[col] = 1.0 - ss_res / max(ss_tot, 1e-12)
    return betas, resids, r2s


def attach_stage1_residuals(df: pd.DataFrame, resids: dict[str, np.ndarray]) -> pd.DataFrame:
    """Aşama 1 artıklarını (u_ENERGCPI, u_FOOD, u_FOOD_L1, u_SERV) DataFrame'e ekler."""
    out = df.copy()
    out["u_ENERGCPI"] = resids["ENERGCPI"]
    out["u_FOOD"] = resids["FOOD"]
    out["u_FOOD_L1"] = pd.Series(resids["FOOD"]).shift(1).fillna(0.0).to_numpy(float)
    out["u_SERV"] = resids["SERV"]
    return out


def compute_stage1_residuals_from_betas(
    df_new: pd.DataFrame,
    stage1_betas: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Kayıtlı Aşama 1 modellerini kullanarak yeni gerçekleşen veya senaryo verilerini aynı şekilde ortogonalize eder.

    Eğer bir hedef sütun (ENERGCPI, FOOD, SERV) df_new içinde yoksa (veya NaN ise), o çeyrek için
    saf şok 0.0 (makro değişkenlerle tam uyumlu nötr gerçekleşme) kabul edilir.
    """
    X_m = np.column_stack([np.ones(len(df_new)), df_new[MACRO_STAGE1].to_numpy(float)])
    resids: dict[str, np.ndarray] = {}
    for col in ORTHO_TARGETS:
        y_hat = X_m @ np.asarray(stage1_betas[col], dtype=float)
        if col in df_new.columns:
            y_raw = df_new[col].to_numpy(float)
            u_c = np.where(np.isnan(y_raw), 0.0, y_raw - y_hat)
        else:
            u_c = np.zeros(len(df_new), dtype=float)
        resids[col] = u_c
    return resids


def save_stage1_models_json(
    path: Path,
    stage1_betas: dict[str, np.ndarray],
    stage1_r2: dict[str, float],
    fit_sample_start: str,
    fit_sample_end: str,
) -> None:
    """Aşama 1 (ENERGCPI, FOOD, SERV) ortogonalizasyon modellerini açık JSON formatında kaydeder."""
    col_names = ["CONST"] + MACRO_STAGE1
    models_out = {}
    for col in ORTHO_TARGETS:
        b = np.asarray(stage1_betas[col], dtype=float)
        models_out[col] = {
            "r2": float(stage1_r2[col]),
            "coefficients": {col_names[i]: float(b[i]) for i in range(len(col_names))},
            "beta_vector": b.tolist(),
        }
    payload = {
        "fit_sample": f"{fit_sample_start}-{fit_sample_end}",
        "regressors_order": col_names,
        "targets": ORTHO_TARGETS,
        "models": models_out,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def load_stage1_models_json(path: Path) -> dict[str, np.ndarray]:
    """Kayıtlı JSON dosyasından Aşama 1 ortogonalizasyon katsayı vektörlerini yükler."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return {col: np.asarray(payload["models"][col]["beta_vector"], dtype=float) for col in ORTHO_TARGETS}


def carter_kohn_with_ll(
    y: np.ndarray,
    X: np.ndarray,
    h: np.ndarray,
    Q: np.ndarray,
    theta0: np.ndarray,
    P0: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Carter-Kohn FFBS + kesin 1-adım ileri Kalman log-olabilirliği ve 1-adım tahmin hataları."""
    T, k = X.shape
    theta_f = np.zeros((T, k))
    P_f = np.zeros((T, k, k))
    theta_p = np.zeros((T, k))
    P_p = np.zeros((T, k, k))
    v_1step = np.zeros(T)
    ll = 0.0

    th_prev = theta0.copy()
    P_prev = P0.copy()
    Q_mat = np.diag(Q)

    for t in range(T):
        th_pred = th_prev
        P_pred = P_prev + Q_mat
        theta_p[t] = th_pred
        P_p[t] = P_pred

        xt = X[t]
        Rt = float(np.exp(h[t]))
        ft = max(float(xt @ P_pred @ xt) + Rt, 1e-12)
        err = y[t] - float(xt @ th_pred)
        v_1step[t] = err
        ll += -0.5 * (np.log(2.0 * np.pi) + np.log(ft) + (err ** 2) / ft)

        Kt = (P_pred @ xt) / ft
        th_upd = th_pred + Kt * err
        P_upd = P_pred - np.outer(Kt, xt @ P_pred)
        P_upd = 0.5 * (P_upd + P_upd.T) + 1e-10 * np.eye(k)

        theta_f[t] = th_upd
        P_f[t] = P_upd
        th_prev, P_prev = th_upd, P_upd

    theta_draw = np.zeros((T, k))
    cT, _ = cho_factor(P_f[T - 1], lower=True)
    theta_draw[T - 1] = theta_f[T - 1] + cT @ rng.standard_normal(k)
    for t in range(T - 2, -1, -1):
        cP, lowP = cho_factor(P_p[t + 1], lower=True)
        J = cho_solve((cP, lowP), P_f[t]).T
        mean_b = theta_f[t] + J @ (theta_draw[t + 1] - theta_p[t + 1])
        cov_b = P_f[t] - J @ P_f[t]
        cov_b = 0.5 * (cov_b + cov_b.T) + 1e-10 * np.eye(k)
        cb, _ = cho_factor(cov_b, lower=True)
        theta_draw[t] = mean_b + cb @ rng.standard_normal(k)

    return theta_draw, float(ll), v_1step


def fit_partial_tvp_pc_sv(
    y: np.ndarray,
    X_tvp: np.ndarray,
    Z_fix: np.ndarray,
    q_scale_slope: float = 0.010,
    q_scale_const: float = 0.004,
    nsim: int = 4000,
    burnin: int = 1500,
    seed: int = 2026,
) -> dict:
    """Seçici (Partial) TVP-Phillips Eğrisi + KSC Stokastik Oynaklık Gibbs örnekleyicisi."""
    rng = np.random.default_rng(seed)
    T, k = X_tvp.shape
    m_z = Z_fix.shape[1]

    XZ = np.hstack([X_tvp, Z_fix])
    b_ols = np.linalg.solve(XZ.T @ XZ + 1e-4 * np.eye(k + m_z), XZ.T @ y)
    theta0 = b_ols[:k].copy()
    gamma = b_ols[k:].copy()
    P0 = np.diag(np.full(k, 0.025 ** 2))

    # Kalibre edilmiş yumuşak sinyal-gürültü (Q) önseli (Kara et al. 2017 pürüzsüz evrim)
    nu_q = 40.0
    q_scales = np.full(k, q_scale_slope)
    q_scales[0] = q_scale_const
    S_q = (q_scales ** 2) * (nu_q - 1.0)
    Q = S_q / nu_q

    resid0 = y - XZ @ b_ols
    mu_h = float(np.log(max(np.var(resid0), 1e-6)))
    h = np.full(T, mu_h)
    phi_h = 0.90
    sig2_h = 0.05
    hyper_sv = {
        "nuh": np.array([3.0]), "Sh": np.array([0.10]),
        "phi0": np.array([0.90]), "Vphi": np.array([0.05 ** 2]),
        "mu0": np.array([mu_h]), "Vmu": np.array([10.0]),
    }

    theta_draws = np.zeros((nsim, T, k))
    gamma_draws = np.zeros((nsim, m_z))
    sv_draws = np.zeros((nsim, T))
    Q_draws = np.zeros((nsim, k))
    ll_draws = np.zeros(nsim)
    fit_draws = np.zeros((nsim, T))
    v1_draws = np.zeros((nsim, T))

    # Sabit katsayılar için hafif Bayesian büzüştürme (ridge prior var = 0.5^2)
    inv_Vg = np.eye(m_z) / (0.5 ** 2)

    for isim in range(nsim + burnin):
        y_adj = y - Z_fix @ gamma
        theta, ll_cur, v1_cur = carter_kohn_with_ll(y_adj, X_tvp, h, Q, theta0, P0, rng)

        y_g = y - np.sum(X_tvp * theta, axis=1)
        w = np.exp(-h)
        Zw = Z_fix.T * w[None, :]
        Kg = inv_Vg + Zw @ Z_fix
        Kg = 0.5 * (Kg + Kg.T)
        cg, lowg = cho_factor(Kg, lower=True)
        g_hat = cho_solve((cg, lowg), Zw @ y_g)
        gamma = g_hat + solve_triangular(cg.T, rng.standard_normal(m_z), lower=False)

        dth = np.diff(theta, axis=0)
        for j in range(k):
            Q[j] = 1.0 / rng.gamma(
                0.5 * (nu_q + T - 1),
                1.0 / (0.5 * (S_q[j] + float(np.sum(dth[:, j] ** 2)))),
            )

        yhat = np.sum(X_tvp * theta, axis=1) + Z_fix @ gamma
        eps = y - yhat
        ystar = np.log(eps ** 2 + 1e-4)
        h = bvar_m.ksc_ar1_mean(ystar, h, mu_h, phi_h, sig2_h, rng)
        mu_arr, phi_arr, sig_arr = bvar_m.sv_params(
            h[:, None], np.array([mu_h]), np.array([phi_h]), hyper_sv, rng
        )
        mu_h, phi_h, sig2_h = float(mu_arr[0]), float(phi_arr[0]), float(sig_arr[0])

        if isim >= burnin:
            r = isim - burnin
            theta_draws[r] = theta
            gamma_draws[r] = gamma
            sv_draws[r] = np.exp(0.5 * h)
            Q_draws[r] = Q
            ll_draws[r] = ll_cur
            fit_draws[r] = yhat
            v1_draws[r] = v1_cur

    yhat_med = np.median(fit_draws, axis=0)
    resid_med = y - yhat_med
    v1_med = np.median(v1_draws, axis=0)
    return {
        "theta_med": np.median(theta_draws, axis=0),
        "theta_p16": np.percentile(theta_draws, 16, axis=0),
        "theta_p84": np.percentile(theta_draws, 84, axis=0),
        "gamma_med": np.median(gamma_draws, axis=0),
        "gamma_p16": np.percentile(gamma_draws, 16, axis=0),
        "gamma_p84": np.percentile(gamma_draws, 84, axis=0),
        "sv_med": np.median(sv_draws, axis=0),
        "sv_p16": np.percentile(sv_draws, 16, axis=0),
        "sv_p84": np.percentile(sv_draws, 84, axis=0),
        "theta_last_draws": theta_draws[:, -1, :],
        "gamma_draws": gamma_draws,
        "Q_draws": Q_draws,
        "sv_last_draws": sv_draws[:, -1],
        "ll_mean": float(np.mean(ll_draws)),
        "in_rmse_yp": 100.0 * float(np.sqrt(np.mean(resid_med ** 2))),
        "v1_rmse_yp": 100.0 * float(np.sqrt(np.mean(v1_med ** 2))),
        "in_r2": 1.0 - float(np.sum(resid_med ** 2) / np.sum((y - np.mean(y)) ** 2)),
        "dw": float(durbin_watson(resid_med)),
        "lb_q4_p": float(acorr_ljungbox(resid_med, lags=[4], return_df=True)["lb_pvalue"].iloc[0]),
        "yhat_med": yhat_med,
        "resid_med": resid_med,
    }


def _group_contributions_from_arrays(
    X_arr: np.ndarray,
    Z_arr: np.ndarray,
    theta_arr: np.ndarray,
    gamma_vec: np.ndarray,
) -> dict[str, np.ndarray]:
    """Verilen (X, Z) ve (theta_t, gamma) için her makro grubun yüzde puan (yp) katkısını hesaplar."""
    # X_TVP_COLS: 0=CONST, 1=CORED_L1, 2=OGAP_L1, 3=BASKET, 4=WAGE, 5=d_PENSION_BILL_RAW
    # Z_FIX_COLS: 0=BASKET_L1, 1=ADMPRIC, 2=OIL, 3=IMPORT, 4=u_ENERGCPI, 5=u_FOOD, 6=u_FOOD_L1, 7=u_SERV, 8..15=BASE_CTRLS
    tx = 100.0 * (X_arr * theta_arr)
    gz = 100.0 * (Z_arr * gamma_vec[None, :])
    return {
        "Sabit_ve_Atalet": tx[:, 0] + tx[:, 1],
        "Kur_BASKET": tx[:, 3] + gz[:, 0],
        "Ucret_WAGE": tx[:, 4],
        "Cikti_Acigi_OGAP": tx[:, 2],
        "Yonetilen_ADMPRIC": gz[:, 1],
        "Dis_Maliyet_OIL_IMPORT": gz[:, 2] + gz[:, 3],
        "Emekli_PENSION": tx[:, 5],
        "Saf_u_ENERGCPI": gz[:, 4],
        "Saf_u_FOOD": gz[:, 5] + gz[:, 6],
        "Saf_u_SERV": gz[:, 7],
        "Diger_Kontroller": np.sum(gz[:, 8:], axis=1),
    }


def compute_historical_decomposition(
    df: pd.DataFrame,
    y: np.ndarray,
    res: dict,
) -> pd.DataFrame:
    """Tam örneklem (2006Q2–2025Q4) için kesin Tarihsel Ayrıştırma (yüzde puan, toplam = CORED_t)."""
    X_arr = df[X_TVP_COLS].to_numpy(float)
    Z_arr = df[Z_FIX_COLS].to_numpy(float)
    contribs = _group_contributions_from_arrays(X_arr, Z_arr, res["theta_med"], res["gamma_med"])

    hd = pd.DataFrame({"Donem": df["date_str"].tolist(), "CORED_Gercek_pct": 100.0 * y})
    total_hat = np.zeros(len(df))
    for key, _ in DECOMP_GROUPS:
        hd[key] = contribs[key]
        total_hat += contribs[key]
    hd["Model_Tahmin_pct"] = total_hat
    hd["Model_Artigi"] = hd["CORED_Gercek_pct"] - total_hat
    # Doğrulama: toplam katkı + artık == gerçek CORED
    hd["Kontrol_Fark"] = hd["CORED_Gercek_pct"] - (total_hat + hd["Model_Artigi"])
    return hd


def forecast_dynamic_with_decomposition(
    theta_last_draws: np.ndarray,
    gamma_draws: np.ndarray,
    Q_draws: np.ndarray,
    sv_last_draws: np.ndarray,
    X_f: np.ndarray,
    Z_f: np.ndarray,
    last_cored: float,
    dates_f: list[str],
    y_actual: np.ndarray | None = None,
    seed: int = 2026,
) -> dict:
    """Dinamik tahmin (%68 ve %90 güven bantları) + her tahmin çeyreği için otomatik Tahmin Ayrıştırması."""
    rng = np.random.default_rng(seed)
    R = theta_last_draws.shape[0]
    H_f = X_f.shape[0]
    preds = np.zeros((R, H_f))
    ll_oos = np.zeros((R, H_f)) if y_actual is not None else None

    for r in range(R):
        th = theta_last_draws[r].copy()
        gam = gamma_draws[r]
        q_sd = np.sqrt(Q_draws[r])
        sv = float(sv_last_draws[r])
        prev_y = float(last_cored)
        for hh in range(H_f):
            th = th + q_sd * rng.standard_normal(len(th))
            x_h = X_f[hh].copy()
            x_h[1] = prev_y  # CORED_L1 dinamik besleme
            loc = float(x_h @ th + Z_f[hh] @ gam)
            if y_actual is not None and ll_oos is not None:
                ll_oos[r, hh] = norm.logpdf(y_actual[hh], loc=loc, scale=max(sv, 1e-6))
            yh = loc + sv * rng.standard_normal()
            preds[r, hh] = yh
            prev_y = yh

    med_p = np.median(preds, axis=0)
    p16 = np.percentile(preds, 16, axis=0)
    p84 = np.percentile(preds, 84, axis=0)
    p05 = np.percentile(preds, 5, axis=0)
    p95 = np.percentile(preds, 95, axis=0)

    # Tahmin Ayrıştırması (Posterior medyan theta_T ve gamma ile dinamik X_f üzerinden)
    th_med = np.median(theta_last_draws, axis=0)
    gam_med = np.median(gamma_draws, axis=0)
    X_dyn = X_f.copy()
    prev_med = float(last_cored)
    for hh in range(H_f):
        X_dyn[hh, 1] = prev_med
        prev_med = float(X_dyn[hh] @ th_med + Z_f[hh] @ gam_med)
    theta_rep = np.tile(th_med[None, :], (H_f, 1))
    f_contribs = _group_contributions_from_arrays(X_dyn, Z_f, theta_rep, gam_med)

    decomp_rows = []
    for hh in range(H_f):
        row = {"Donem": dates_f[hh], "Tahmin_Medyan_pct": float(100.0 * med_p[hh])}
        s_det = 0.0
        for key, _ in DECOMP_GROUPS:
            val = float(f_contribs[key][hh])
            row[key] = val
            s_det += val
        row["Toplam_Det_pct"] = s_det
        if y_actual is not None:
            row["Gercek_pct"] = float(100.0 * y_actual[hh])
            row["Hata_yp"] = float(100.0 * (y_actual[hh] - med_p[hh]))
        decomp_rows.append(row)

    out = {
        "dates": dates_f,
        "q_med_pct": (100.0 * med_p).tolist(),
        "q_p16_pct": (100.0 * p16).tolist(),
        "q_p84_pct": (100.0 * p84).tolist(),
        "q_p05_pct": (100.0 * p05).tolist(),
        "q_p95_pct": (100.0 * p95).tolist(),
        "decomp": decomp_rows,
    }

    if H_f >= 4:
        ann_draws = np.prod(1.0 + preds[:, :4], axis=1) - 1.0
        out["ann_med_pct"] = float(100.0 * np.median(ann_draws))
        out["ann_p16_pct"] = float(100.0 * np.percentile(ann_draws, 16))
        out["ann_p84_pct"] = float(100.0 * np.percentile(ann_draws, 84))
        out["ann_p05_pct"] = float(100.0 * np.percentile(ann_draws, 5))
        out["ann_p95_pct"] = float(100.0 * np.percentile(ann_draws, 95))

    if y_actual is not None and ll_oos is not None:
        err = y_actual - med_p
        lps = []
        for hh in range(H_f):
            v = ll_oos[:, hh]
            mv = np.max(v)
            lps.append(float(mv + np.log(np.mean(np.exp(v - mv)))))
        out["actual_pct"] = (100.0 * y_actual).tolist()
        out["err_yp"] = (100.0 * err).tolist()
        out["rmse_yp"] = float(100.0 * np.sqrt(np.mean(err ** 2)))
        out["mae_yp"] = float(100.0 * np.mean(np.abs(err)))
        out["in_68_count"] = int(np.sum((y_actual >= p16) & (y_actual <= p84)))
        out["oos_log_score"] = float(np.mean(lps))
        if H_f >= 4:
            ann_act = float(np.exp(np.sum(y_actual[:4])) - 1.0)
            out["ann_actual_pct"] = float(100.0 * ann_act)
            out["ann_err_yp"] = float(100.0 * (ann_act - np.median(ann_draws)))

    return out


def save_posterior(
    path: Path,
    res: dict,
    stage1_betas: dict[str, np.ndarray],
    stage1_r2: dict[str, float],
    df: pd.DataFrame,
) -> None:
    """Anlık (<1 sn) gelecek senaryo tahmini için posterior çekimlerini ve son gözlemleri kaydeder."""
    last_row = df.iloc[-1]
    meta = {
        "last_date": str(last_row["date_str"]),
        "last_cored": float(last_row["CORED"]),
        "last_ogap": float(last_row["OGAP"]),
        "last_basket": float(last_row["BASKET"]),
        "last_u_food": float(last_row["u_FOOD"]),
        "stage1_r2": stage1_r2,
        "x_tvp_cols": X_TVP_COLS,
        "z_fix_cols": Z_FIX_COLS,
        "macro_stage1": MACRO_STAGE1,
    }
    np.savez_compressed(
        path,
        theta_last_draws=res["theta_last_draws"],
        gamma_draws=res["gamma_draws"],
        Q_draws=res["Q_draws"],
        sv_last_draws=res["sv_last_draws"],
        beta_energcpi=stage1_betas["ENERGCPI"],
        beta_food=stage1_betas["FOOD"],
        beta_serv=stage1_betas["SERV"],
        meta_json=np.array(json.dumps(meta)),
    )


def load_posterior(path: Path) -> dict:
    """Kaydedilmiş TVP-Phillips posterior dosyasını yükler."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    return {
        "theta_last_draws": z["theta_last_draws"],
        "gamma_draws": z["gamma_draws"],
        "Q_draws": z["Q_draws"],
        "sv_last_draws": z["sv_last_draws"],
        "stage1_betas": {
            "ENERGCPI": z["beta_energcpi"],
            "FOOD": z["beta_food"],
            "SERV": z["beta_serv"],
        },
        "meta": meta,
    }
