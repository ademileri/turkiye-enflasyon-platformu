"""Nihai TVP-Phillips Eğrisi Motoru — Kara & Sarıkaya (2021, ERF WP 2121) Tam-18 Kalman TVP-Phillips (Test-2).

Hem Çekirdek Enflasyon (CORED — v1) hem Manşet Enflasyon (CPI — v2) hedeflerini destekler.

Metodoloji:
  1. Kara & Sarıkaya (2021) Denklem (1) / Tablo 2 gecikme yapısı:
       TARGET_{t-1} (atalet), BASKET_{t..t-4} (5 çeyrek), IMPORT_{t, t-1}, WAGE_MA4_t (4Ç HO),
       OGAP_t (MVF Geniş İşsizlik), ADMPRIC_t, d18Q3, d18Q4
  2. Eklenen değişkenler & Test-2 Ortogonalizasyonu:
       - OIL_t, OIL_{t-1} (petrol fiyat değişimi)
       - PENS_EX6_t (6A geçmiş TÜFE enflasyonu üstü saf reel emekli ödemesi artışı)
       - Petrol-Dışı Saf İthalat (IMPORT_NONOIL): IMPORT'un OIL (t, t-1) üzerinden arındırılmış artığı
       - Saf Enerji (u_ENERGCPI_t, gecikmesiz): ENERGCPI'nin yalnızca OIL (t, t-1) ve BASKET (t..t-2) üzerinden arındırılmış artığı
       - Saf Hizmet (u_SERV_t) & Saf Gıda (u_FOOD_t, gecikmesiz): FWL-tam (TARGET_{t-1} dahil tüm makro değişkenler üzerine) arındırılmış artıklar
  3. Tam-18 Kalman Filtresi + RTS Düzgünleştirici (Kara, Öğünç & Sarıkaya 2017 / Kara & Sarıkaya 2021):
       - 18 iktisadi parametrenin tamamı zaman içinde değişir; yalnızca tek seferlik kuklalar (d18Q3, d18Q4, DUMCOV1..4, S_Q1..S_Q3) sabittir.
       - Sıfır gelecek sızıntılı başlangıç durumu (2006Q2–2016Q4 tek haneli dönem öncülü).
       - Filtrelenmiş (3Ç hareketli ortalama, Ek 3 standardı) & Düzgünleştirilmiş yollar, Tarihsel Ayrıştırma ve Dinamik Koşullu Tahmin.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bvarx_svo_core as bvar_m
import bvarx_svo_cpi as cpi_m

PROJ_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = PROJ_DIR / "outputs"
PLOT_DATA_DIR = OUT_DIR / "plot_data"

STAGE1_MACRO_COLS = [
    "CONST", "TARGET_L1",
    "BASKET", "BASKET_L1", "BASKET_L2", "BASKET_L3", "BASKET_L4",
    "IMPORT_RAW", "IMPORT_RAW_L1", "OIL", "OIL_L1",
    "WAGE_MA4", "OGAP", "ADMPRIC", "PENS_EX6",
    "D18Q3", "D18Q4", "DUMCOV1", "DUMCOV2", "DUMCOV3", "DUMCOV4",
    "S_Q1", "S_Q2", "S_Q3",
]

STAGE1_ENERG_COLS = ["CONST", "OIL", "OIL_L1", "BASKET", "BASKET_L1", "BASKET_L2"]
STAGE1_IMPORT_COLS = ["CONST", "OIL", "OIL_L1"]

# Tüm 18 iktisadi parametre zamanla değişen (TVP)
X_TVP_COLS = [
    "CONST", "TARGET_L1",
    "BASKET", "BASKET_L1", "BASKET_L2", "BASKET_L3", "BASKET_L4",
    "IMPORT_NOIL", "IMPORT_NOIL_L1",
    "WAGE_MA4", "OGAP",
    "OIL", "OIL_L1",
    "ADMPRIC", "PENS_EX6",
    "u_SERV", "u_FOOD", "u_ENERGCPI",
]

# Sabit kukla bloğu
Z_DUM_COLS = [
    "D18Q3", "D18Q4",
    "DUMCOV1", "DUMCOV2", "DUMCOV3", "DUMCOV4",
    "S_Q1", "S_Q2", "S_Q3",
]

DECOMP_GROUPS = [
    ("Sabit_ve_Atalet", "Sabit + Atalet (t-1)"),
    ("Kur_BASKET", "Kur (BASKET t..t-4)"),
    ("Ucret_WAGE", "Ücret (WAGE 4Ç MA)"),
    ("Cikti_Acigi_OGAP", "Çıktı Açığı (OGAP)"),
    ("Petrol_OIL", "Petrol (OIL t, t-1)"),
    ("Ithalat_IMPORT", "Petrol-Dışı İthalat (t, t-1)"),
    ("Yonetilen_ADMPRIC", "Yönetilen Fiyatlar (ADMPRIC)"),
    ("Emekli_PENSION", "Emekli (Excess6M)"),
    ("Saf_u_SERV", "Saf Hizmet Şoku (u_SERV)"),
    ("Saf_u_FOOD", "Saf Gıda Şoku (u_FOOD)"),
    ("Saf_u_ENERGCPI", "Saf Enerji Şoku (u_ENERGCPI)"),
    ("Diger_Kontroller", "Kuklalar (2018 + COVID + Mevs.)"),
]


def prepare_tvp_dataframe(target: str = "CORED", end_date: str | None = None) -> pd.DataFrame:
    """CORED (v1) veya CPI (v2) için Kara & Sarıkaya (2021) Tam-18 TVP veri setini (2006Q2–...) hazırlar."""
    tgt = target.upper()
    if tgt == "CPI":
        sub, _, X_exo, _ = cpi_m.load_cpi_dataset(end_date=end_date)
        pens_col = X_exo[:, cpi_m.PENS_EXO_IDX]
    else:
        sub, _, X_exo, _ = bvar_m.load_final_dataset(end_date=end_date)
        pens_col = X_exo[:, bvar_m.PENS_EXO_IDX]

    df = sub.copy()
    df["OGAP"] = df["OGAP_MVF_GENIS"]
    df["date_str"] = df["date"].astype(str).str.upper()
    df["CONST"] = 1.0
    df["PENS_EX6"] = pens_col
    df["TARGET"] = df[tgt].to_numpy(float)
    df["TARGET_L1"] = df["TARGET"].shift(1)
    for l in range(1, 5):
        df[f"BASKET_L{l}"] = df["BASKET"].shift(l)
    df["IMPORT_RAW"] = df["IMPORT"].to_numpy(float)
    df["IMPORT_RAW_L1"] = df["IMPORT"].shift(1)
    df["OIL_L1"] = df["OIL"].shift(1)
    df["WAGE_MA4"] = df["WAGE"].rolling(4).mean()
    df["D18Q3"] = (df["date"] == "2018q3").astype(float)
    df["D18Q4"] = (df["date"] == "2018q4").astype(float)

    req = [
        "TARGET", "TARGET_L1",
        "BASKET", "BASKET_L1", "BASKET_L2", "BASKET_L3", "BASKET_L4",
        "IMPORT_RAW", "IMPORT_RAW_L1", "OIL", "OIL_L1",
        "WAGE_MA4", "OGAP", "ADMPRIC", "PENS_EX6",
        "ENERGCPI", "FOOD", "SERV",
    ]
    return df.dropna(subset=req).reset_index(drop=True)


def fit_stage1_test2(
    df: pd.DataFrame,
    fit_mask: np.ndarray,
    alpha_macro: float = 0.005,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, float]]:
    """Test-2 Aşama 1 Ortogonalizasyonu:
    - SERV & FOOD: FWL-tam (TARGET_L1 dahil tüm makro değişkenler üzerine hafif Ridge)
    - ENERGCPI -> Saf Enerji (u_ENERGCPI): yalnızca OIL (t, t-1) ve BASKET (t..t-2) üzerine OLS
    - IMPORT -> Petrol-Dışı Saf İthalat (IMPORT_NOIL): yalnızca OIL (t, t-1) üzerine OLS
    """
    out = df.copy()
    betas: dict[str, np.ndarray] = {}
    r2s: dict[str, float] = {}

    # 1) SERV ve FOOD (FWL-tam)
    Xm_all = df[STAGE1_MACRO_COLS].to_numpy(float)
    Xm_tr = Xm_all[fit_mask]
    reg_m = alpha_macro * np.eye(Xm_tr.shape[1])
    reg_m[0, 0] = 0.0
    for col in ["SERV", "FOOD"]:
        y_all = df[col].to_numpy(float)
        y_tr = y_all[fit_mask]
        b = np.linalg.solve(Xm_tr.T @ Xm_tr + reg_m, Xm_tr.T @ y_tr)
        u_all = y_all - Xm_all @ b
        r2 = 1.0 - float(np.sum((y_tr - Xm_tr @ b) ** 2) / max(np.sum((y_tr - np.mean(y_tr)) ** 2), 1e-12))
        betas[col] = b
        r2s[col] = r2
        out[f"u_{col}"] = u_all

    # 2) ENERGCPI -> Saf Enerji (sadece OIL t, t-1 ve BASKET t..t-2 üzerinden)
    Xe_all = df[STAGE1_ENERG_COLS].to_numpy(float)
    Xe_tr = Xe_all[fit_mask]
    y_e = df["ENERGCPI"].to_numpy(float)
    b_e = np.linalg.solve(Xe_tr.T @ Xe_tr + 1e-6 * np.eye(Xe_tr.shape[1]), Xe_tr.T @ y_e[fit_mask])
    out["u_ENERGCPI"] = y_e - Xe_all @ b_e
    r2s["ENERGCPI"] = 1.0 - float(np.sum((y_e[fit_mask] - Xe_tr @ b_e) ** 2) / max(np.sum((y_e[fit_mask] - np.mean(y_e[fit_mask])) ** 2), 1e-12))
    betas["ENERGCPI"] = b_e

    # 3) IMPORT -> Petrol-Dışı Saf İthalat (sadece OIL t, t-1 üzerinden)
    Xi_all = df[STAGE1_IMPORT_COLS].to_numpy(float)
    Xi_tr = Xi_all[fit_mask]
    y_i = df["IMPORT_RAW"].to_numpy(float)
    b_i = np.linalg.solve(Xi_tr.T @ Xi_tr + 1e-6 * np.eye(Xi_tr.shape[1]), Xi_tr.T @ y_i[fit_mask])
    u_imp = y_i - Xi_all @ b_i
    out["IMPORT_NOIL"] = u_imp
    out["IMPORT_NOIL_L1"] = pd.Series(u_imp).shift(1).fillna(0.0).to_numpy(float)
    r2s["IMPORT_NONOIL"] = 1.0 - float(np.sum((y_i[fit_mask] - Xi_tr @ b_i) ** 2) / max(np.sum((y_i[fit_mask] - np.mean(y_i[fit_mask])) ** 2), 1e-12))
    betas["IMPORT_NONOIL"] = b_i

    return betas, out, r2s


def apply_stage1_test2(df_new: pd.DataFrame, s1_betas: dict[str, np.ndarray], prev_import_noil: float = 0.0) -> pd.DataFrame:
    """Kayıtlı Test-2 Aşama-1 katsayılarını yeni gerçekleşen veya senaryo veri setine uygular."""
    out = df_new.copy()
    # Petrol-dışı saf ithalat
    Xi = out[STAGE1_IMPORT_COLS].to_numpy(float)
    b_i = np.asarray(s1_betas["IMPORT_NONOIL"], dtype=float)
    u_imp = out["IMPORT_RAW"].to_numpy(float) - Xi @ b_i
    out["IMPORT_NOIL"] = u_imp
    imp_l1 = np.empty_like(u_imp)
    imp_l1[0] = prev_import_noil
    if len(u_imp) > 1:
        imp_l1[1:] = u_imp[:-1]
    out["IMPORT_NOIL_L1"] = imp_l1

    # Saf Enerji (OIL + BASKET arındırmalı)
    Xe = out[STAGE1_ENERG_COLS].to_numpy(float)
    b_e = np.asarray(s1_betas["ENERGCPI"], dtype=float)
    if "ENERGCPI" in out.columns:
        raw_e = out["ENERGCPI"].to_numpy(float)
        out["u_ENERGCPI"] = np.where(np.isnan(raw_e), 0.0, raw_e - Xe @ b_e)
    else:
        out["u_ENERGCPI"] = 0.0

    # Saf Hizmet ve Saf Gıda
    Xm = out[STAGE1_MACRO_COLS].to_numpy(float)
    for col in ["SERV", "FOOD"]:
        b_c = np.asarray(s1_betas[col], dtype=float)
        if col in out.columns:
            raw_c = out[col].to_numpy(float)
            out[f"u_{col}"] = np.where(np.isnan(raw_c), 0.0, raw_c - Xm @ b_c)
        else:
            out[f"u_{col}"] = 0.0
    return out


def fit_kara_kalman_tvp(
    y: np.ndarray,
    X_tvp: np.ndarray,
    Z_dum: np.ndarray,
    x_cols: list[str] = X_TVP_COLS,
    q_base: float = 0.0065,
    q_const: float = 0.0010,
    p0_scale: float = 0.055,
    r_floor_yp: float = 0.55,
    init_n: int = 43,
) -> dict:
    """Kara, Öğünç & Sarıkaya (2017) & Kara & Sarıkaya (2021) Tam-18 Kalman Filtresi + RTS Düzgünleştirici."""
    T, k = X_tvp.shape
    m = Z_dum.shape[1]

    XZ = np.hstack([X_tvp, Z_dum])
    reg_all = 0.005 * np.eye(k + m)
    reg_all[0, 0] = 0.0
    b_all = np.linalg.solve(XZ.T @ XZ + reg_all, XZ.T @ y)
    gamma = b_all[k:].copy()

    # Sıfır gelecek sızıntılı başlangıç theta0 (yalnızca ilk tek haneli dönem + nötr literatür öncülü)
    n0 = min(init_n, T)
    X0 = X_tvp[:n0]
    y0 = y[:n0] - Z_dum[:n0] @ gamma
    prior0 = np.zeros(k)
    init_priors = {
        "CONST": 0.010, "TARGET_L1": 0.12,
        "BASKET": 0.04, "BASKET_L1": 0.07, "BASKET_L2": 0.03, "BASKET_L3": 0.02, "BASKET_L4": 0.00,
        "IMPORT_NOIL": 0.07, "IMPORT_NOIL_L1": 0.06,
        "WAGE_MA4": 0.16, "OGAP": 0.10,
        "OIL": 0.01, "OIL_L1": 0.00,
        "ADMPRIC": 0.15, "PENS_EX6": 0.04,
        "u_SERV": 0.30, "u_FOOD": 0.14, "u_ENERGCPI": 0.15,
    }
    for nm, val in init_priors.items():
        if nm in x_cols:
            prior0[x_cols.index(nm)] = val

    reg0 = 0.015 * np.eye(k)
    reg0[0, 0] = 1e-4
    theta0 = np.linalg.solve(X0.T @ X0 + reg0, X0.T @ y0 + reg0 @ prior0)

    p0_diag = np.full(k, p0_scale ** 2)
    p0_diag[0] = (0.004) ** 2
    P0 = np.diag(p0_diag)

    q_mults = {
        "TARGET_L1": 1.50,
        "BASKET": 1.55, "BASKET_L1": 1.25, "BASKET_L2": 1.00, "BASKET_L3": 0.85, "BASKET_L4": 0.70,
        "IMPORT_NOIL": 1.05, "IMPORT_NOIL_L1": 0.90,
        "WAGE_MA4": 1.35, "OGAP": 1.00,
        "OIL": 0.85, "OIL_L1": 0.75,
        "ADMPRIC": 1.15, "PENS_EX6": 1.00,
        "u_SERV": 1.00, "u_FOOD": 0.90, "u_ENERGCPI": 0.90,
    }
    q_vec = np.full(k, q_base)
    q_vec[0] = q_const
    for nm, mult in q_mults.items():
        if nm in x_cols:
            q_vec[x_cols.index(nm)] = q_base * mult
    Q_mat = np.diag(q_vec ** 2)

    r_floor = (r_floor_yp / 100.0) ** 2
    R_t = np.full(T, max(r_floor, float(np.var(y - XZ @ b_all))))

    for _ in range(6):
        y_adj = y - Z_dum @ gamma
        th_f = np.zeros((T, k))
        P_f = np.zeros((T, k, k))
        th_p = np.zeros((T, k))
        P_p = np.zeros((T, k, k))
        v1 = np.zeros(T)
        ll = 0.0

        th_prev = theta0.copy()
        P_prev = P0.copy()
        for t in range(T):
            th_pr = th_prev
            P_pr = P_prev + Q_mat
            th_p[t], P_p[t] = th_pr, P_pr

            xt = X_tvp[t]
            ft = max(float(xt @ P_pr @ xt) + R_t[t], 1e-12)
            err = y_adj[t] - float(xt @ th_pr)
            v1[t] = err
            ll += -0.5 * (np.log(2.0 * np.pi) + np.log(ft) + (err ** 2) / ft)

            Kt = (P_pr @ xt) / ft
            th_u = th_pr + Kt * err
            P_u = P_pr - np.outer(Kt, xt @ P_pr)
            P_u = 0.5 * (P_u + P_u.T) + 1e-10 * np.eye(k)
            th_f[t], P_f[t] = th_u, P_u
            th_prev, P_prev = th_u, P_u

        # RTS Smoother
        th_s = np.zeros((T, k))
        P_s = np.zeros((T, k, k))
        th_s[T - 1], P_s[T - 1] = th_f[T - 1], P_f[T - 1]
        for t in range(T - 2, -1, -1):
            cP, lowP = cho_factor(P_p[t + 1], lower=True)
            J = cho_solve((cP, lowP), P_f[t]).T
            th_s[t] = th_f[t] + J @ (th_s[t + 1] - th_p[t + 1])
            P_s[t] = P_f[t] + J @ (P_s[t + 1] - P_p[t + 1]) @ J.T
            P_s[t] = 0.5 * (P_s[t] + P_s[t].T) + 1e-10 * np.eye(k)

        # Kuklalar GLS güncellemesi
        y_g = y - np.sum(X_tvp * th_s, axis=1)
        w = 1.0 / R_t
        Zw = Z_dum.T * w[None, :]
        gamma = np.linalg.solve(Zw @ Z_dum + 0.005 * np.eye(m), Zw @ y_g)

        # 1-adım yeniliklerden zamanla değişen ölçüm varyansı
        v2_roll = pd.Series(v1 ** 2).rolling(12, min_periods=1, center=True).mean().to_numpy(float)
        R_t = np.maximum(0.4 * v2_roll + 0.6 * float(np.mean(v1[min(4, T - 1):] ** 2)), r_floor)

    yhat_f = np.sum(X_tvp * th_f, axis=1) + Z_dum @ gamma
    yhat_s = np.sum(X_tvp * th_s, axis=1) + Z_dum @ gamma
    resid_s = y - yhat_s
    se_f = np.sqrt(np.maximum(np.diagonal(P_f, axis1=1, axis2=2), 1e-12))
    se_s = np.sqrt(np.maximum(np.diagonal(P_s, axis1=1, axis2=2), 1e-12))

    return {
        "th_f": th_f, "se_f": se_f, "P_f": P_f,
        "th_s": th_s, "se_s": se_s, "P_s": P_s,
        "gamma": gamma, "R_t": R_t, "Q_mat": Q_mat,
        "ll": float(ll),
        "v1_rmse_yp": 100.0 * float(np.sqrt(np.mean(v1[min(4, T - 1):] ** 2))),
        "in_rmse_f_yp": 100.0 * float(np.sqrt(np.mean((y - yhat_f) ** 2))),
        "in_rmse_yp": 100.0 * float(np.sqrt(np.mean(resid_s ** 2))),
        "in_r2": 1.0 - float(np.sum(resid_s ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-12)),
        "dw": float(durbin_watson(resid_s)),
        "lb_q4_p": float(acorr_ljungbox(resid_s, lags=[4], return_df=True)["lb_pvalue"].iloc[0]),
        "yhat_med": yhat_s,
        "resid_med": resid_s,
    }


def extract_tvp_paths(df: pd.DataFrame, res: dict) -> pd.DataFrame:
    """Kara & Sarıkaya (2021) Ek 3 standardında (3Ç filtrelenmiş hareketli ortalama + ±1 SH) tüm 12 kanal yolunu döndürür."""
    th = pd.DataFrame(res["th_f"], columns=X_TVP_COLS).rolling(3, min_periods=1).mean()
    se = pd.DataFrame(res["se_f"], columns=X_TVP_COLS).rolling(3, min_periods=1).mean()
    ar = np.clip(th["TARGET_L1"], -0.20, 0.80)
    mlr = 1.0 / (1.0 - ar)
    kur_sr = th[["BASKET", "BASKET_L1", "BASKET_L2", "BASKET_L3", "BASKET_L4"]].sum(axis=1)
    kur_se = np.sqrt(sum(se[c] ** 2 for c in ["BASKET", "BASKET_L1", "BASKET_L2", "BASKET_L3", "BASKET_L4"]))
    imp_sr = th["IMPORT_NOIL"] + th["IMPORT_NOIL_L1"]
    imp_se = np.sqrt(se["IMPORT_NOIL"] ** 2 + se["IMPORT_NOIL_L1"] ** 2)
    oil_sr = th["OIL"] + th["OIL_L1"]
    oil_se = np.sqrt(se["OIL"] ** 2 + se["OIL_L1"] ** 2)
    katilik = (((1.0 + th["CONST"]) ** 4 - 1.0) * 100.0) / (1.0 - ar)

    return pd.DataFrame({
        "Donem": df["date_str"].values,
        "Sabit_pct": 100.0 * th["CONST"],
        "Katilik_Yillik_pct": katilik,
        "Atalet_pct": 100.0 * ar,
        "Atalet_SE": 100.0 * se["TARGET_L1"],
        "Kur_t_pct": 100.0 * th["BASKET"],
        "Kur_t_SE": 100.0 * se["BASKET"],
        "Kur_SR_pct": 100.0 * kur_sr,
        "Kur_LR_pct": 100.0 * kur_sr * mlr,
        "Kur_LR_SE": 100.0 * kur_se * mlr,
        "Import_SR_pct": 100.0 * imp_sr,
        "Import_LR_pct": 100.0 * imp_sr * mlr,
        "Import_LR_SE": 100.0 * imp_se * mlr,
        "Wage_SR_pct": 100.0 * th["WAGE_MA4"],
        "Wage_LR_pct": 100.0 * th["WAGE_MA4"] * mlr,
        "Wage_LR_SE": 100.0 * se["WAGE_MA4"] * mlr,
        "OGAP_1Q_pct": 100.0 * th["OGAP"],
        "OGAP_4Q_pct": 100.0 * 4.0 * th["OGAP"] * mlr,
        "OGAP_4Q_SE": 100.0 * 4.0 * se["OGAP"] * mlr,
        "OIL_SR_pct": 100.0 * oil_sr,
        "OIL_LR_pct": 100.0 * oil_sr * mlr,
        "OIL_LR_SE": 100.0 * oil_se * mlr,
        "ADM_LR_pct": 100.0 * th["ADMPRIC"] * mlr,
        "ADM_LR_SE": 100.0 * se["ADMPRIC"] * mlr,
        "PENSION_LR_pct": 100.0 * th["PENS_EX6"] * mlr,
        "PENSION_LR_SE": 100.0 * se["PENS_EX6"] * mlr,
        "u_SERV_pct": 100.0 * th["u_SERV"],
        "u_SERV_SE": 100.0 * se["u_SERV"],
        "u_FOOD_pct": 100.0 * th["u_FOOD"],
        "u_FOOD_SE": 100.0 * se["u_FOOD"],
        "u_ENERG_pct": 100.0 * th["u_ENERGCPI"],
        "u_ENERG_SE": 100.0 * se["u_ENERGCPI"],
    })


def extract_passthrough_table(paths_df: pd.DataFrame) -> pd.DataFrame:
    """Son çeyrek (2026Q4) Kısa & Uzun Dönem Geçişkenlik özet tablosu (tüm 12 kanal)."""
    last = paths_df.iloc[-1]
    rows = [
        ("Atalet (TARGET_{t-1})", last["Atalet_pct"], last["Atalet_pct"], last["Atalet_SE"]),
        ("Kur Sepeti (BASKET t..t-4)", last["Kur_SR_pct"], last["Kur_LR_pct"], last["Kur_LR_SE"]),
        ("Eşanlı Kur (BASKET_t)", last["Kur_t_pct"], last["Kur_t_pct"], last["Kur_t_SE"]),
        ("Petrol-Dışı İthalat (t, t-1)", last["Import_SR_pct"], last["Import_LR_pct"], last["Import_LR_SE"]),
        ("Ücret (WAGE 4Ç MA)", last["Wage_SR_pct"], last["Wage_LR_pct"], last["Wage_LR_SE"]),
        ("Çıktı Açığı (OGAP 1Ç / 4Ç Kalıcı)", last["OGAP_1Q_pct"], last["OGAP_4Q_pct"], last["OGAP_4Q_SE"]),
        ("Petrol (OIL t, t-1)", last["OIL_SR_pct"], last["OIL_LR_pct"], last["OIL_LR_SE"]),
        ("Yönetilen Fiyatlar (ADMPRIC)", last["ADM_LR_pct"] * (1.0 - last["Atalet_pct"] / 100.0), last["ADM_LR_pct"], last["ADM_LR_SE"]),
        ("Emekli Ödemeleri (Excess6M)", last["PENSION_LR_pct"] * (1.0 - last["Atalet_pct"] / 100.0), last["PENSION_LR_pct"], last["PENSION_LR_SE"]),
        ("Saf Hizmet Şoku (u_SERV_t)", last["u_SERV_pct"], last["u_SERV_pct"] / (1.0 - last["Atalet_pct"] / 100.0), last["u_SERV_SE"]),
        ("Saf Gıda Şoku (u_FOOD_t)", last["u_FOOD_pct"], last["u_FOOD_pct"] / (1.0 - last["Atalet_pct"] / 100.0), last["u_FOOD_SE"]),
        ("Saf Enerji Şoku (u_ENERGCPI_t)", last["u_ENERG_pct"], last["u_ENERG_pct"] / (1.0 - last["Atalet_pct"] / 100.0), last["u_ENERG_SE"]),
    ]
    return pd.DataFrame(rows, columns=["Kanal", "Kisa_Donem_pct", "Uzun_Donem_pct", "SE_yp"])


def _group_contributions(X_arr: np.ndarray, Z_arr: np.ndarray, th_arr: np.ndarray, gam: np.ndarray) -> dict[str, np.ndarray]:
    ix = {c: i for i, c in enumerate(X_TVP_COLS)}
    c_x = lambda cols: sum(X_arr[:, ix[c]] * th_arr[:, ix[c]] for c in cols)
    return {
        "Sabit_ve_Atalet": 100.0 * c_x(["CONST", "TARGET_L1"]),
        "Kur_BASKET": 100.0 * c_x(["BASKET", "BASKET_L1", "BASKET_L2", "BASKET_L3", "BASKET_L4"]),
        "Ucret_WAGE": 100.0 * c_x(["WAGE_MA4"]),
        "Cikti_Acigi_OGAP": 100.0 * c_x(["OGAP"]),
        "Petrol_OIL": 100.0 * c_x(["OIL", "OIL_L1"]),
        "Ithalat_IMPORT": 100.0 * c_x(["IMPORT_NOIL", "IMPORT_NOIL_L1"]),
        "Yonetilen_ADMPRIC": 100.0 * c_x(["ADMPRIC"]),
        "Emekli_PENSION": 100.0 * c_x(["PENS_EX6"]),
        "Saf_u_SERV": 100.0 * c_x(["u_SERV"]),
        "Saf_u_FOOD": 100.0 * c_x(["u_FOOD"]),
        "Saf_u_ENERGCPI": 100.0 * c_x(["u_ENERGCPI"]),
        "Diger_Kontroller": 100.0 * (Z_arr @ gam),
    }


def compute_historical_decomposition(df: pd.DataFrame, y: np.ndarray, res: dict) -> pd.DataFrame:
    """Tam örneklem için kesin toplamlı Tarihsel Ayrıştırma tablosunu üretir (RTS smoother ile)."""
    X_arr = df[X_TVP_COLS].to_numpy(float)
    Z_arr = df[Z_DUM_COLS].to_numpy(float)
    contrib = _group_contributions(X_arr, Z_arr, res["th_s"], res["gamma"])
    out = pd.DataFrame({"Donem": df["date_str"].values, "Gercek_pct": 100.0 * y, "Model_Fit_pct": 100.0 * res["yhat_med"]})
    for key, _ in DECOMP_GROUPS:
        out[key] = contrib[key]
    out["Artik_yp"] = out["Gercek_pct"] - out["Model_Fit_pct"]
    return out


def forecast_dynamic_with_decomposition(
    post: dict,
    df_sc: pd.DataFrame,
    last_y: float,
    n_sim: int = 2000,
    seed: int = 2026,
) -> dict:
    """Son Kalman filtresi durumundan ileriye dönük dinamik koşullu tahmin + belirsizlik bandı + katkı ayrıştırması."""
    rng = np.random.default_rng(seed)
    th_end = np.asarray(post["th_f_last"], dtype=float)
    P_end = np.asarray(post["P_f_last"], dtype=float)
    Q_mat = np.asarray(post["Q_mat"], dtype=float)
    gam = np.asarray(post["gamma"], dtype=float)
    sig_e = float(np.sqrt(post["R_last"]))

    k = len(X_TVP_COLS)
    idx_ar = X_TVP_COLS.index("TARGET_L1")
    X_o = df_sc[X_TVP_COLS].to_numpy(float)
    Z_o = df_sc[Z_DUM_COLS].to_numpy(float)
    H = len(df_sc)

    # Deterministik medyan yol + kesin katkı ayrıştırması
    y_det = np.zeros(H)
    X_det = X_o.copy()
    y_prev = float(last_y)
    for h in range(H):
        X_det[h, idx_ar] = y_prev
        yh = float(X_det[h] @ th_end + Z_o[h] @ gam)
        y_det[h] = yh
        y_prev = yh

    th_rep = np.tile(th_end[None, :], (H, 1))
    contrib = _group_contributions(X_det, Z_o, th_rep, gam)
    decomp_df = pd.DataFrame({"Donem": df_sc["Donem"].values if "Donem" in df_sc.columns else df_sc["date_str"].values, "TVP_Tahmin_pct": 100.0 * y_det})
    for key, _ in DECOMP_GROUPS:
        decomp_df[key] = contrib[key]

    # Monte Carlo belirsizlik bandı
    cP, _ = cho_factor(0.5 * (P_end + P_end.T) + 1e-10 * np.eye(k), lower=True)
    sd_q = np.sqrt(np.maximum(np.diag(Q_mat), 1e-12))
    y_sim = np.zeros((n_sim, H))
    for r in range(n_sim):
        th = th_end + cP @ rng.standard_normal(k)
        yp = float(last_y)
        for h in range(H):
            th = th + sd_q * rng.standard_normal(k)
            th[idx_ar] = np.clip(th[idx_ar], 0.0, 0.85)
            xh = X_o[h].copy()
            xh[idx_ar] = yp
            yh = float(xh @ th + Z_o[h] @ gam) + sig_e * rng.standard_normal()
            y_sim[r, h] = yh
            yp = yh

    return {
        "med": 100.0 * y_det,
        "p16": 100.0 * np.percentile(y_sim, 16, axis=0),
        "p84": 100.0 * np.percentile(y_sim, 84, axis=0),
        "p05": 100.0 * np.percentile(y_sim, 5, axis=0),
        "p95": 100.0 * np.percentile(y_sim, 95, axis=0),
        "decomp_df": decomp_df,
    }


def build_posterior_dict(
    target: str,
    df_fit: pd.DataFrame,
    res: dict,
    s1_betas: dict[str, np.ndarray],
    s1_r2: dict[str, float],
) -> dict:
    """Kaydetme veya bellek içi simülasyon için standart posterior sözlüğünü oluşturur."""
    meta = {
        "target": target.upper(),
        "model_name": f"Kara & Sarıkaya (2021) Tam-18 Kalman TVP-Phillips (Test-2 — {target.upper()})",
        "fit_start": str(df_fit["date_str"].iloc[0]),
        "fit_end": str(df_fit["date_str"].iloc[-1]),
        "T": int(len(df_fit)),
        "last_target": float(df_fit["TARGET"].iloc[-1]),
        "last_import_noil": float(df_fit["IMPORT_NOIL"].iloc[-1]),
        "last_4_basket": df_fit["BASKET"].iloc[-4:].to_numpy(float).tolist(),
        "last_1_oil": float(df_fit["OIL"].iloc[-1]),
        "last_1_import_raw": float(df_fit["IMPORT_RAW"].iloc[-1]),
        "last_3_wage": df_fit["WAGE"].iloc[-3:].to_numpy(float).tolist(),
        "stage1_r2": {k: float(v) for k, v in s1_r2.items()},
    }
    return {
        "th_f_last": res["th_f"][-1],
        "P_f_last": res["P_f"][-1],
        "th_s_last": res["th_s"][-1],
        "Q_mat": res["Q_mat"],
        "gamma": res["gamma"],
        "R_last": float(res["R_t"][-1]),
        "stage1_betas": {k: np.asarray(v, dtype=float) for k, v in s1_betas.items()},
        "meta": meta,
    }


def save_posterior(path: Path, post: dict) -> None:
    """Kalman TVP posterior sözlüğünü .npz olarak diske kaydeder."""
    payload = {
        "th_f_last": np.asarray(post["th_f_last"], dtype=float),
        "P_f_last": np.asarray(post["P_f_last"], dtype=float),
        "th_s_last": np.asarray(post["th_s_last"], dtype=float),
        "Q_mat": np.asarray(post["Q_mat"], dtype=float),
        "gamma": np.asarray(post["gamma"], dtype=float),
        "R_last": np.array([float(post["R_last"])], dtype=float),
        "meta_json": np.array([json.dumps(post["meta"], ensure_ascii=False)]),
    }
    for k, v in post["stage1_betas"].items():
        payload[f"s1_{k}"] = np.asarray(v, dtype=float)
    np.savez_compressed(path, **payload)


def load_posterior(path: Path) -> dict:
    """Diskteki .npz Kalman TVP posterior dosyasını yükler."""
    z = np.load(path, allow_pickle=False)
    s1_betas = {k[3:]: z[k] for k in z.files if k.startswith("s1_")}
    meta = json.loads(str(z["meta_json"][0]))
    return {
        "th_f_last": z["th_f_last"],
        "P_f_last": z["P_f_last"],
        "th_s_last": z["th_s_last"],
        "Q_mat": z["Q_mat"],
        "gamma": z["gamma"],
        "R_last": float(z["R_last"][0]),
        "stage1_betas": s1_betas,
        "meta": meta,
    }
