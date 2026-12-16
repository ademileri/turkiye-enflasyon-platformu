"""Analitik Hesaplama Motoru — BVARX-SVO & Ortho3 TVP-Phillips Web Platformu."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from scipy.linalg import solve_triangular

PROJ_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJ_DIR / "model"
OUT_DIR = PROJ_DIR / "outputs"
PLOT_DATA_DIR = OUT_DIR / "plot_data"
DATA_DIR = PROJ_DIR / "data"

if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import bvarx_svo_core as bvar_m
import bvarx_svo_cpi as cpi_m
import forecast_bvar_2030 as f30
import tvp_phillips_core as tvp_m

VAR_META = {
    "OIL": ("Brent Petrol", "Çeyreklik % değişim (USD/varil)", "EIA / Bloomberg"),
    "IMPORT": ("İthalat Birim Değer", "Çeyreklik % değişim (USD, 2015=100)", "TÜİK / TCMB EVDS3"),
    "BASKET": ("Sepet Döviz Kuru", "0.5×USD/TRY + 0.5×EUR/TRY alış (% değişim)", "TCMB EVDS3"),
    "OGAP": ("Çıktı Açığı", "Çok Değişkenli Filtre — Geniş Tanımlı İşsizlik (%)", "MVF Model Çıktısı"),
    "WAGE": ("Brüt Ücret-Maaş Endeksi", "Sanayi, İnşaat & Hizmetler (MA, TA, % değişim)", "TÜİK / TCMB EVDS3"),
    "ADMPRIC": ("Yönetilen/Yönlendirilen Fiyatlar", "Kamu kontrolündeki fiyat/tarife endeksi (% değişim)", "TCMB / TÜİK"),
    "ENERGCPI": ("Enerji TÜFE", "Mevsim etkisinden arındırılmış (% değişim)", "TÜİK / TCMB EVDS3"),
    "FOOD": ("Gıda ve Alkolsüz İçecekler TÜFE", "Mevsim etkisinden arındırılmış (% değişim)", "TÜİK / TCMB EVDS3"),
    "BASICGOOD": ("Temel Mallar TÜFE", "Mevsim etkisinden arındırılmış (OKTG18, % değişim)", "TÜİK / TCMB EVDS3"),
    "SERV": ("Hizmet TÜFE", "Mevsim etkisinden arındırılmış (% değişim)", "TÜİK / TCMB EVDS3"),
    "CORED": ("Çekirdek Enflasyon (D Endeksi)", "İşlenmemiş gıda, alkol ve tütün hariç TÜFE (MA, %)", "TÜİK / TCMB Hesabı"),
    "CPI": ("Manşet Enflasyon (Genel TÜFE)", "Mevsim etkisinden arındırılmış Genel TÜFE (OKTG01, %)", "TÜİK / TCMB EVDS3"),
}

SEASONAL_WEIGHTS = {
    "WAGE": np.array([0.40, 0.23, 0.20, 0.17]),
    "ADMPRIC": np.array([0.35, 0.20, 0.28, 0.17]),
    "SERV": np.array([0.30, 0.25, 0.23, 0.22]),
    "BASICGOOD": np.array([0.25, 0.25, 0.25, 0.25]),
    "FOOD": np.array([0.28, 0.24, 0.23, 0.25]),
    "PENSION": np.array([0.50, 0.00, 0.50, 0.00]),
    "FDEM": np.array([0.25, 0.25, 0.25, 0.25]),
}

COND_EDIT_COLS = bvar_m.ENDO_NAMES + ["PENSION", "FDEM"]


def get_endo_names(target: str = "CORED") -> list[str]:
    return cpi_m.ENDO_NAMES if target == "CPI" else bvar_m.ENDO_NAMES


def get_cond_edit_cols(target: str = "CORED") -> list[str]:
    return get_endo_names(target) + ["PENSION", "FDEM"]


def build_forecast_quarters(last_fit_date: str, end_year: int = 2031) -> list[str]:
    """Aktif fit bitiş çeyreğinin hemen sonrasından end_year Q4'e kadar çeyrek listesi üretir."""
    s = str(last_fit_date).strip().upper()
    yr = int(s[:4])
    q = int(s[-1])
    out: list[str] = []
    while True:
        q += 1
        if q > 4:
            q = 1
            yr += 1
        if yr > end_year:
            break
        out.append(f"{yr}Q{q}")
    return out


def load_static_bundle() -> dict:
    """Varsayılan kayıtlı (2005Q2–2026Q4) CORED (v1) ve CPI (v2) posteriorlarını ve doğrulama/analiz tablolarını yükler."""
    npz_b = np.load(OUT_DIR / "final_model_posterior.npz", allow_pickle=False)
    bvar_post = {k: npz_b[k] for k in ["B", "Atri", "Psi_mat", "h_last", "mu_h", "phi", "sig2_h", "Y_last_p", "D_last_p"]}
    if "last_pens_dev" in npz_b:
        bvar_post["last_pens_dev"] = npz_b["last_pens_dev"]
    tvp_post = tvp_m.load_posterior(OUT_DIR / "final_tvp_phillips_posterior.npz")
    tvp_cpi_npz = OUT_DIR / "final_tvp_phillips_cpi_posterior.npz"
    tvp_cpi_post = tvp_m.load_posterior(tvp_cpi_npz) if tvp_cpi_npz.exists() else None

    bvar_json = json.loads((OUT_DIR / "final_model_results.json").read_text(encoding="utf-8"))
    tvp_json = json.loads((OUT_DIR / "final_tvp_phillips_results.json").read_text(encoding="utf-8"))
    tvp_cpi_json_p = OUT_DIR / "final_tvp_phillips_cpi_results.json"
    tvp_cpi_json = json.loads(tvp_cpi_json_p.read_text(encoding="utf-8")) if tvp_cpi_json_p.exists() else None
    stage1_json_p = OUT_DIR / "stage1_orthogonalization_models.json"
    stage1_json = json.loads(stage1_json_p.read_text(encoding="utf-8")) if stage1_json_p.exists() else {}

    sub_full, Y_full, X_full, D_full = bvar_m.load_final_dataset(end_date=None)
    sub_full["OGAP"] = sub_full["OGAP_MVF_GENIS"]

    bvar_shd_p = PLOT_DATA_DIR / "final_structural_decomp.csv"
    if bvar_shd_p.exists():
        bvar_struct_hd = pd.read_csv(bvar_shd_p)
    else:
        bvar_struct_hd = bvar_m.compute_structural_historical_decomposition(
            bvar_post, Y_full, X_full, D_full, sub_full["date"].tolist(), p=2, n_draws_hd=800
        )
    bvar_shock_hd = pd.read_csv(PLOT_DATA_DIR / "final_historical_decomp.csv")
    tvp_hd = pd.read_csv(PLOT_DATA_DIR / "tvp_historical_decomp.csv")
    tvp_coef_paths = pd.read_csv(PLOT_DATA_DIR / "tvp_coef_paths.csv")
    tvp_pt = pd.read_csv(PLOT_DATA_DIR / "tvp_passthrough.csv")
    eval_new_p = PLOT_DATA_DIR / "bvar_vs_tvp_2025_eval.csv"
    eval_25_26 = pd.read_csv(eval_new_p if eval_new_p.exists() else (PLOT_DATA_DIR / "eval_2025_2026_bvar_vs_tvp.csv"))

    tvp_cpi_hd = pd.read_csv(PLOT_DATA_DIR / "tvp_cpi_historical_decomp.csv") if (PLOT_DATA_DIR / "tvp_cpi_historical_decomp.csv").exists() else None
    tvp_cpi_coef_paths = pd.read_csv(PLOT_DATA_DIR / "tvp_cpi_coef_paths.csv") if (PLOT_DATA_DIR / "tvp_cpi_coef_paths.csv").exists() else None
    tvp_cpi_pt = pd.read_csv(PLOT_DATA_DIR / "tvp_cpi_passthrough.csv") if (PLOT_DATA_DIR / "tvp_cpi_passthrough.csv").exists() else None
    eval_cpi_tvp_p = PLOT_DATA_DIR / "bvar_vs_tvp_cpi_2025_eval.csv"
    eval_cpi_25_26 = pd.read_csv(eval_cpi_tvp_p) if eval_cpi_tvp_p.exists() else None

    pension_df_path = PLOT_DATA_DIR / "pension_ogap_analysis.csv"
    pension_df = pd.read_csv(pension_df_path) if pension_df_path.exists() else None

    # Versiyon 2: Manşet Enflasyon (CPI) BVARX-SVO posterior ve tabloları
    cpi_post, cpi_json, cpi_struct_hd, cpi_shock_hd, cpi_oos_25_26 = None, None, None, None, None
    cpi_npz_path = OUT_DIR / "final_cpi_model_posterior.npz"
    if cpi_npz_path.exists():
        npz_c = np.load(cpi_npz_path, allow_pickle=False)
        cpi_post = {k: npz_c[k] for k in ["B", "Atri", "Psi_mat", "h_last", "mu_h", "phi", "sig2_h", "Y_last_p", "D_last_p"]}
        if "last_pens_dev" in npz_c:
            cpi_post["last_pens_dev"] = npz_c["last_pens_dev"]
        cpi_json = json.loads((OUT_DIR / "final_cpi_model_results.json").read_text(encoding="utf-8"))
        cpi_shd_p = PLOT_DATA_DIR / "cpi_structural_decomp.csv"
        if cpi_shd_p.exists():
            cpi_struct_hd = pd.read_csv(cpi_shd_p)
        else:
            _, Y_cpi_f, X_cpi_f, D_cpi_f = cpi_m.load_cpi_dataset(end_date=None)
            cpi_struct_hd = cpi_m.compute_cpi_structural_hd(
                cpi_post, Y_cpi_f, X_cpi_f, D_cpi_f, sub_full["date"].tolist(), p=2, n_draws_hd=800
            )
        cpi_hd_p = PLOT_DATA_DIR / "cpi_historical_decomp.csv"
        if cpi_hd_p.exists():
            cpi_shock_hd = pd.read_csv(cpi_hd_p)
        cpi_oos_p = PLOT_DATA_DIR / "cpi_2025_2026_oos.csv"
        if cpi_oos_p.exists():
            cpi_oos_25_26 = pd.read_csv(cpi_oos_p)

    return {
        "bvar_post": bvar_post,
        "cpi_post": cpi_post,
        "tvp_post": tvp_post,
        "tvp_cpi_post": tvp_cpi_post,
        "bvar_json": bvar_json,
        "cpi_json": cpi_json,
        "tvp_json": tvp_json,
        "tvp_cpi_json": tvp_cpi_json,
        "stage1_json": stage1_json,
        "hist_sub": sub_full,
        "bvar_struct_hd": bvar_struct_hd,
        "bvar_shock_hd": bvar_shock_hd,
        "cpi_struct_hd": cpi_struct_hd,
        "cpi_shock_hd": cpi_shock_hd,
        "cpi_oos_25_26": cpi_oos_25_26,
        "tvp_hd": tvp_hd,
        "tvp_coef_paths": tvp_coef_paths,
        "tvp_pt": tvp_pt,
        "tvp_cpi_hd": tvp_cpi_hd,
        "tvp_cpi_coef_paths": tvp_cpi_coef_paths,
        "tvp_cpi_pt": tvp_cpi_pt,
        "eval_25_26": eval_25_26,
        "eval_cpi_25_26": eval_cpi_25_26,
        "pension_df": pension_df,
    }


def compute_live_pt_and_fevd(
    bvar_post: dict, H: int = 12, max_draws: int = 1500, target: str = "CORED"
) -> dict:
    """Aktif BVARX-SVO posterior çekimlerinden (CORED v1 veya CPI v2) canlı Geçişkenlik, FEVD ve Villani Denge tablosu üretir."""
    endo_names = get_endo_names(target)
    idx_tgt = len(endo_names) - 1

    B_all = bvar_post["B"].astype(np.float64)
    Atri_all = bvar_post["Atri"].astype(np.float64)
    Psi_all = bvar_post["Psi_mat"].astype(np.float64)
    mu_h_all = bvar_post["mu_h"].astype(np.float64)

    R_tot, n, _ = B_all.shape
    p = bvar_m.FINAL_HYPER["p"]
    k_lag = n * p
    I_n = np.eye(n)

    idxs = np.linspace(0, R_tot - 1, min(max_draws, R_tot), dtype=int)
    M = len(idxs)

    cum_c = np.zeros((M, H + 1, n))
    cum_o = np.zeros((M, H + 1, n))
    fevd_d = np.zeros((M, H + 1, n))
    pens_cum = np.zeros((M, H + 1, n))

    for m_i, r in enumerate(idxs):
        B_lags = B_all[r, :, :k_lag]
        c_pens_t = B_all[r, :, k_lag + bvar_m.PENS_EXO_IDX]
        c_pens_l1 = B_all[r, :, k_lag + bvar_m.PENS_L1_EXO_IDX] if B_all.shape[2] > k_lag + bvar_m.PENS_L1_EXO_IDX else np.zeros(n)
        irf_p = bvar_m.compute_var_irf_2step(B_lags, c_pens_t, c_pens_l1, n, p, H)
        pens_cum[m_i] = np.cumsum(irf_p, axis=0)

        A0_inv = solve_triangular(Atri_all[r], I_n, lower=True)
        sd_avg = np.exp(0.5 * mu_h_all[r])
        P_chol = A0_inv * sd_avg[None, :]
        Psi_ma = bvar_m.compute_ma_matrices(B_lags, n, p, H)
        Th = np.einsum("hij,jk->hik", Psi_ma, P_chol)
        Th_c = Th[:, idx_tgt, :]
        cum_c[m_i] = np.cumsum(Th_c, axis=0)
        cum_o[m_i] = np.cumsum(np.diagonal(Th, axis1=1, axis2=2), axis=0)
        f_num = np.cumsum(Th_c ** 2, axis=0)
        fevd_d[m_i] = f_num / np.maximum(np.sum(f_num, axis=1, keepdims=True), 1e-15)

    shock_cols = [v for v in endo_names if v != target] + ["PENSION_BILL"]
    pt_h_med = pd.DataFrame({"Ufuk_Ceyrek": np.arange(H + 1)})
    pt_summary_rows = []

    for sh in shock_cols:
        med_v, lo_v, hi_v, ppos_v = np.zeros(H + 1), np.zeros(H + 1), np.zeros(H + 1), np.zeros(H + 1)
        if sh == "PENSION_BILL":
            rat_all = 100.0 * pens_cum[:, :, idx_tgt]
            for hh in range(H + 1):
                med_v[hh] = float(np.median(rat_all[:, hh]))
                lo_v[hh] = float(np.percentile(rat_all[:, hh], 16))
                hi_v[hh] = float(np.percentile(rat_all[:, hh], 84))
                ppos_v[hh] = 100.0 * float(np.mean(rat_all[:, hh] > 0))
        else:
            jj = endo_names.index(sh)
            for hh in range(H + 1):
                num, den = cum_c[:, hh, jj], cum_o[:, hh, jj]
                v = den > 1e-4
                if np.sum(v) > 20:
                    rat = 100.0 * (num[v] / den[v])
                    med_v[hh] = float(np.median(rat))
                    lo_v[hh] = float(np.percentile(rat, 16))
                    hi_v[hh] = float(np.percentile(rat, 84))
                    ppos_v[hh] = 100.0 * float(np.mean(rat > 0))

        pt_h_med[sh] = med_v
        pt_summary_rows.append({
            "Şok / Değişken": sh,
            "Etki (h=0, %)": med_v[0],
            "2 Çeyrek (%)": med_v[2],
            "4 Çeyrek (%)": med_v[4],
            "8 Çeyrek (%)": med_v[8],
            "8Ç %68 Alt (%)": lo_v[8],
            "8Ç %68 Üst (%)": hi_v[8],
            "12 Çeyrek (%)": med_v[12],
            "P(>0, 8Ç %)": ppos_v[8],
        })

    fevd_med = 100.0 * np.median(fevd_d, axis=0)
    fevd_df = pd.DataFrame(fevd_med, columns=endo_names)
    fevd_df.insert(0, "Ufuk_Ceyrek", np.arange(H + 1))

    v_rows = []
    for i, v in enumerate(endo_names):
        r1_m = 100.0 * float(np.median(Psi_all[:, i, 0]))
        r2_m = 100.0 * float(np.median(Psi_all[:, i, 1]))
        r2_l = 100.0 * float(np.percentile(Psi_all[:, i, 1], 16))
        r2_h = 100.0 * float(np.percentile(Psi_all[:, i, 1], 84))
        ann2 = r2_m if v == "OGAP" else 100.0 * ((1.0 + r2_m / 100.0) ** 4 - 1.0)
        nm_tr, desc_tr, src_tr = VAR_META[v]
        v_rows.append({
            "Sıra": i + 1,
            "Kod": v,
            "Değişken Adı": nm_tr,
            "Tanım": desc_tr,
            "Kaynak": src_tr,
            "R1 Denge (2005–2021Q3, %)": round(r1_m, 2),
            "R2 Denge (2021Q4+, %)": round(r2_m, 2),
            "R2 %68 Aralığı": f"[{r2_l:.2f}%, {r2_h:.2f}%]",
            "R2 İma Edilen Yıllık (%)": round(ann2, 1),
        })

    return {
        "pt_summary_df": pd.DataFrame(pt_summary_rows),
        "pt_horizons_df": pt_h_med,
        "fevd_df": fevd_df,
        "villani_df": pd.DataFrame(v_rows),
    }


def compute_live_irf_for_shock(
    bvar_post: dict,
    shock_name: str,
    shock_mode: str = "norm",
    H: int = 12,
    max_draws: int = 1500,
    target: str = "CORED",
) -> dict:
    """Seçilen herhangi bir yapısal şok (PENSION_BILL veya 11 endojen değişken) için tüm 11 değişkenin
    hem Çeyreklik (QoQ) hem Kümülatif (Cum) IRF patikalarını (%68 ve %90 güven bantlarıyla) hesaplar.
    """
    endo_names = get_endo_names(target)
    B_all = bvar_post["B"].astype(np.float64)
    Atri_all = bvar_post["Atri"].astype(np.float64)
    mu_h_all = bvar_post["mu_h"].astype(np.float64)

    R_tot, n, _ = B_all.shape
    p = bvar_m.FINAL_HYPER["p"]
    k_lag = n * p
    I_n = np.eye(n)
    idxs = np.linspace(0, R_tot - 1, min(max_draws, R_tot), dtype=int)
    M = len(idxs)

    irf_q = np.zeros((M, H + 1, n))

    if shock_name == "PENSION_BILL":
        shock_label = "+10 yp Emekli Ödemeleri (PENSION_BILL) Şoku"
        for m_i, r in enumerate(idxs):
            B_lags = B_all[r, :, :k_lag]
            c0 = B_all[r, :, k_lag + bvar_m.PENS_EXO_IDX] * 10.0
            c1 = (
                B_all[r, :, k_lag + bvar_m.PENS_L1_EXO_IDX] * 10.0
                if B_all.shape[2] > k_lag + bvar_m.PENS_L1_EXO_IDX
                else np.zeros(n)
            )
            irf_q[m_i] = bvar_m.compute_var_irf_2step(B_lags, c0, c1, n, p, H)
    else:
        j_sh = endo_names.index(shock_name)
        norm_size = 1.0 if shock_name == "OGAP" else 10.0
        shock_label = (
            f"+{norm_size:.0f} yp {shock_name} Şoku"
            if shock_mode == "norm"
            else f"1 Standart Sapma {shock_name} Şoku"
        )
        for m_i, r in enumerate(idxs):
            B_lags = B_all[r, :, :k_lag]
            A0_inv = solve_triangular(Atri_all[r], I_n, lower=True)
            if shock_mode == "norm":
                imp = A0_inv[:, j_sh] * norm_size
            else:
                sd_j = 100.0 * float(np.exp(0.5 * mu_h_all[r, j_sh]))
                imp = A0_inv[:, j_sh] * sd_j
            irf_q[m_i] = bvar_m.compute_var_irf(B_lags, imp, n, p, H)

    irf_c = np.cumsum(irf_q, axis=1)

    def _pack(arr: np.ndarray) -> dict[str, pd.DataFrame]:
        out_map = {}
        for j, v in enumerate(endo_names):
            sub = arr[:, :, j]
            out_map[v] = pd.DataFrame({
                "h": np.arange(H + 1),
                "med": np.median(sub, axis=0),
                "p16": np.percentile(sub, 16, axis=0),
                "p84": np.percentile(sub, 84, axis=0),
                "p05": np.percentile(sub, 5, axis=0),
                "p95": np.percentile(sub, 95, axis=0),
                "prob_pos": 100.0 * np.mean(sub > 0, axis=0),
            })
        return out_map

    return {
        "shock_label": shock_label,
        "qoq": _pack(irf_q),
        "cum": _pack(irf_c),
    }


def _refit_tvp_window(target: str, start_q: str, end_q: str) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Seçilen örneklem aralığında Tam-18 Kalman TVP-Phillips (Test-2) modelini CORED veya CPI için yeniden tahmin eder."""
    tgt = target.upper()
    df_tvp = tvp_m.prepare_tvp_dataframe(target=tgt, end_date=None)
    t_mask = ((df_tvp["date"] >= max(start_q.lower(), "2006q2")) & (df_tvp["date"] <= end_q.lower())).to_numpy(bool)
    df_t = df_tvp[t_mask].copy().reset_index(drop=True)
    s1_betas, df_t, s1_r2 = tvp_m.fit_stage1_test2(df_t, np.ones(len(df_t), dtype=bool))
    res_tvp = tvp_m.fit_kara_kalman_tvp(
        df_t["TARGET"].to_numpy(float),
        df_t[tvp_m.X_TVP_COLS].to_numpy(float),
        df_t[tvp_m.Z_DUM_COLS].to_numpy(float),
    )
    new_tvp_post = tvp_m.build_posterior_dict(tgt, df_t, res_tvp, s1_betas, s1_r2)
    new_tvp_hd = tvp_m.compute_historical_decomposition(df_t, df_t["TARGET"].to_numpy(float), res_tvp)
    new_tvp_paths = tvp_m.extract_tvp_paths(df_t, res_tvp)
    new_tvp_pt = tvp_m.extract_passthrough_table(new_tvp_paths)
    return new_tvp_post, new_tvp_hd, new_tvp_paths, new_tvp_pt


def refit_both_models(start_q: str, end_q: str, nsim: int = 2500, target: str = "CORED") -> dict:
    """Seçilen örneklem aralığında aktif hedef (CORED v1 + TVP veya CPI v2 + TVP) modellerini yeniden tahmin eder."""
    if target == "CPI":
        sub_f, Y_f, X_f, D_f = cpi_m.load_cpi_dataset(end_date=end_q.lower())
        m_st = (sub_f["date"] >= start_q.lower()).to_numpy(bool)
        sub_b = sub_f[m_st].reset_index(drop=True)
        sub_b["OGAP"] = sub_b["OGAP_MVF_GENIS"]

        _, new_cpi_post = cpi_m.fit_villani_bvarx_svo_cpi(
            Y_f[m_st], X_f[m_st], D_f[m_st],
            p=cpi_m.FINAL_HYPER["p"], lam1=cpi_m.FINAL_HYPER["lam1"],
            lam2=cpi_m.FINAL_HYPER["lam2"], lam3=cpi_m.FINAL_HYPER["lam3"],
            nsim=nsim, burnin=max(800, nsim // 3), seed=2026, save_posterior=True,
        )
        new_cpi_shd = cpi_m.compute_cpi_structural_hd(
            new_cpi_post, Y_f[m_st], X_f[m_st], D_f[m_st], sub_b["date"].tolist(), p=2, n_draws_hd=600
        )
        new_tvp_post, new_tvp_hd, new_tvp_paths, new_tvp_pt = _refit_tvp_window("CPI", start_q, end_q)
        return {
            "bvar_post": new_cpi_post,
            "tvp_post": new_tvp_post,
            "hist_sub": sub_b,
            "bvar_struct_hd": new_cpi_shd,
            "tvp_hd": new_tvp_hd,
            "tvp_paths": new_tvp_paths,
            "tvp_pt": new_tvp_pt,
            "label": f"{start_q.upper()} – {end_q.upper()} (CPI v2 + Tam-18 TVP Özel Fit, nsim={nsim})",
        }

    sub_f, Y_f, X_f, D_f = bvar_m.load_final_dataset(end_date=end_q.lower())
    m_st = (sub_f["date"] >= start_q.lower()).to_numpy(bool)
    sub_b = sub_f[m_st].reset_index(drop=True)
    sub_b["OGAP"] = sub_b["OGAP_MVF_GENIS"]

    _, new_bvar_post = bvar_m.fit_villani_bvarx_svo(
        Y_f[m_st], X_f[m_st], D_f[m_st],
        p=bvar_m.FINAL_HYPER["p"], lam1=bvar_m.FINAL_HYPER["lam1"],
        lam2=bvar_m.FINAL_HYPER["lam2"], lam3=bvar_m.FINAL_HYPER["lam3"],
        nsim=nsim, burnin=max(800, nsim // 3), seed=2026,
    )
    new_bvar_shd = bvar_m.compute_structural_historical_decomposition(
        new_bvar_post, Y_f[m_st], X_f[m_st], D_f[m_st], sub_b["date"].tolist(), p=2, n_draws_hd=600
    )
    new_tvp_post, new_tvp_hd, new_tvp_paths, new_tvp_pt = _refit_tvp_window("CORED", start_q, end_q)
    return {
        "bvar_post": new_bvar_post,
        "tvp_post": new_tvp_post,
        "hist_sub": sub_b,
        "bvar_struct_hd": new_bvar_shd,
        "tvp_hd": new_tvp_hd,
        "tvp_paths": new_tvp_paths,
        "tvp_pt": new_tvp_pt,
        "label": f"{start_q.upper()} – {end_q.upper()} (CORED v1 + Tam-18 TVP Özel Fit, nsim={nsim})",
    }


def reconcile_annual_and_quarterly(
    df_q_pct: pd.DataFrame,
    df_ann_pct: pd.DataFrame,
    target_cols: list[str],
) -> pd.DataFrame:
    """Hem yıllık kümüle (%) hem çeyreklik (%) koşulları uyumlu hale getirir (10 endojen + PENSION + FDEM)."""
    out = df_q_pct.copy()
    out["Yil"] = out["Donem"].str[:4].astype(int)
    for _, arow in df_ann_pct.iterrows():
        yr = int(arow["Yil"])
        idxs = out.index[out["Yil"] == yr].tolist()
        if len(idxs) != 4:
            continue
        for col in target_cols:
            if col not in arow.index or col not in out.columns:
                continue
            ann_val = arow[col]
            if pd.isna(ann_val):
                continue
            q_vals = pd.to_numeric(out.loc[idxs, col], errors="coerce").to_numpy(dtype=float, copy=True)
            missing = np.isnan(q_vals)
            if not np.any(missing):
                continue
            w = SEASONAL_WEIGHTS.get(col, np.array([0.25, 0.25, 0.25, 0.25]))
            w_sum = float(np.sum(w[missing]))
            w_miss = (w[missing] / w_sum) if w_sum > 1e-9 else (np.ones(int(np.sum(missing))) / float(np.sum(missing)))
            if col == "OGAP":
                q_vals[missing] = (4.0 * float(ann_val) - float(np.nansum(q_vals))) / np.sum(missing)
            else:
                known_prod = float(np.prod(1.0 + q_vals[~missing] / 100.0))
                target_rem = max((1.0 + float(ann_val) / 100.0) / max(known_prod, 1e-6), 0.1)
                q_vals[missing] = 100.0 * (target_rem ** w_miss - 1.0)
            out.loc[idxs, col] = q_vals
    return out.drop(columns=["Yil"])


def compute_macro_shock_forecast_decomp(
    bvar_post: dict,
    hist_sub: pd.DataFrame,
    df_cond_dec: pd.DataFrame,
    index_pension: bool = True,
    target: str = "CORED",
    max_draws: int = 500,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Villani R2 ortalaması FEVD-8Ç ile ayrıştırılmış Makro Şok Bazlı (Toplam Etki)
    hem Çeyreklik (QoQ %) hem Çeyreksel Frekansta Yıllık (YoY %) tahmin ayrıştırmasını üretir.
    """
    endo_names = get_endo_names(target)
    idx_tgt = len(endo_names) - 1
    hist_fdem = float(hist_sub["FDEM"].mean())

    B_all = bvar_post["B"].astype(np.float64)
    Atri_all = bvar_post["Atri"].astype(np.float64)
    Psi_all = bvar_post["Psi_mat"].astype(np.float64)
    h_last = bvar_post["h_last"].astype(np.float64)
    mu_h = bvar_post["mu_h"].astype(np.float64)
    phi = bvar_post["phi"].astype(np.float64)
    sig2_h = bvar_post["sig2_h"].astype(np.float64)
    Y_last_p = bvar_post["Y_last_p"].astype(np.float64)
    D_last_p = bvar_post["D_last_p"].astype(np.float64)
    init_pens_dev = float(bvar_post["last_pens_dev"][0]) if "last_pens_dev" in bvar_post else (0.005 - bvar_m.PENSION_EQ_MEAN_R2)

    quarters = df_cond_dec["Donem"].astype(str).str.upper().tolist()
    Y_cond = df_cond_dec[endo_names].to_numpy(float)
    fdem_raw = pd.to_numeric(df_cond_dec["FDEM"], errors="coerce").to_numpy(float) if "FDEM" in df_cond_dec.columns else np.full(len(quarters), np.nan)
    fdem_vec = np.where(np.isfinite(fdem_raw), fdem_raw, hist_fdem)
    pens_cond = pd.to_numeric(df_cond_dec["PENSION"], errors="coerce").to_numpy(float) if "PENSION" in df_cond_dec.columns else np.full(len(quarters), np.nan)

    R_tot, n, _ = B_all.shape
    p = 2
    H_f = len(quarters)
    idxs = np.linspace(0, R_tot - 1, min(max_draws, R_tot), dtype=int)
    M = len(idxs)
    rng = np.random.default_rng(seed)
    D_r2 = np.array([0.0, 1.0])
    I_n = np.eye(n)
    idx_fdem = bvar_m.EXO_NAMES.index("FDEM")
    idx_sq1, idx_sq2, idx_sq3 = bvar_m.EXO_NAMES.index("S_Q1"), bvar_m.EXO_NAMES.index("S_Q2"), bvar_m.EXO_NAMES.index("S_Q3")
    k_exo = len(bvar_m.EXO_NAMES)
    n_lags = n * p

    c_base = np.zeros((M, H_f))
    c_shocks = np.zeros((M, H_f, n))
    c_pens = np.zeros((M, H_f))
    c_fdem = np.zeros((M, H_f))
    c_seas = np.zeros((M, H_f))
    tgt_tot = np.zeros((M, H_f))
    fevd8_d = np.zeros((M, n))

    for m_i, r in enumerate(idxs):
        B = B_all[r]; A0 = Atri_all[r]; Psi = Psi_all[r]; mu_r2 = Psi @ D_r2
        B_lags = B[:, :n_lags]; C_exo = B[:, n_lags:]
        A0_inv = solve_triangular(A0, I_n, lower=True)
        Phi_ma = bvar_m.compute_ma_matrices(B_lags, n, p, max(H_f, 8))

        # 8Ç FEVD ağırlıkları
        P_chol = A0_inv * np.exp(0.5 * mu_h[r])[None, :]
        Th8 = np.einsum("hij,jk->hik", Phi_ma[:9], P_chol)[:, idx_tgt, :]
        f8 = np.sum(Th8 ** 2, axis=0)
        fevd8_d[m_i] = f8 / max(float(np.sum(f8)), 1e-15)

        Y_hist = [Y_last_p[i].copy() for i in range(p)]
        Y_tilde_hist = [Y_last_p[i] - Psi @ D_last_p[i] for i in range(p)]
        h_cur = h_last[r].copy()
        sig_h = np.sqrt(np.maximum(sig2_h[r], 1e-10))
        prev_pens_dev = init_pens_dev

        yt_init = [Y_tilde_hist[0].copy(), Y_tilde_hist[1].copy()]
        for hh in range(H_f):
            yn_i = B_lags @ np.concatenate([yt_init[-1], yt_init[-2]])
            c_base[m_i, hh] = 100.0 * (mu_r2[idx_tgt] + yn_i[idx_tgt])
            yt_init.append(yn_i)

        eps_path = np.zeros((H_f, n))
        x_path = np.zeros((H_f, k_exo))
        for hh, q in enumerate(quarters):
            ql = q.lower()
            x_exo = np.zeros(k_exo)
            x_exo[idx_fdem] = fdem_vec[hh] - bvar_m.FDEM_EQ_MEAN
            x_exo[idx_sq1] = (1.0 if ql.endswith("q1") else 0.0) - 0.25
            x_exo[idx_sq2] = (1.0 if ql.endswith("q2") else 0.0) - 0.25
            x_exo[idx_sq3] = (1.0 if ql.endswith("q3") else 0.0) - 0.25
            is_hike_q = ql.endswith("q1") or ql.endswith("q3")
            infl_6m = (
                max(float((1.0 + Y_hist[-1][idx_tgt]) * (1.0 + Y_hist[-2][idx_tgt]) - 1.0), 0.0)
                if is_hike_q
                else 0.0
            )
            if np.isfinite(pens_cond[hh]):
                x_exo[bvar_m.PENS_EXO_IDX] = float(pens_cond[hh]) - infl_6m
            elif index_pension and is_hike_q:
                x_exo[bvar_m.PENS_EXO_IDX] = 0.0
            else:
                x_exo[bvar_m.PENS_EXO_IDX] = 0.0 - infl_6m
            x_exo[bvar_m.PENS_L1_EXO_IDX] = prev_pens_dev
            prev_pens_dev = x_exo[bvar_m.PENS_EXO_IDX]
            x_path[hh] = x_exo

            lags = np.concatenate([Y_tilde_hist[-1], Y_tilde_hist[-2]])
            yhat = B @ np.concatenate([lags, x_exo])
            h_cur = np.clip(mu_h[r] + phi[r] * (h_cur - mu_h[r]) + sig_h * rng.standard_normal(n), -12.0, 2.0)
            sd_vec = np.exp(0.5 * h_cur)
            e_vec = np.zeros(n)
            for ii in range(n):
                if not np.isnan(Y_cond[hh, ii]):
                    e_vec[ii] = (Y_cond[hh, ii] - mu_r2[ii]) - yhat[ii]
                else:
                    cond_shift = -float(A0[ii, :ii] @ e_vec[:ii]) if ii > 0 else 0.0
                    e_vec[ii] = cond_shift + sd_vec[ii] * rng.standard_normal()

            eps_path[hh] = A0 @ e_vec
            yt_new = yhat + e_vec
            y_new = mu_r2 + yt_new
            tgt_tot[m_i, hh] = 100.0 * y_new[idx_tgt]
            Y_hist.append(y_new)
            Y_tilde_hist.append(yt_new)

        for hh in range(H_f):
            for s in range(hh + 1):
                M_hs = Phi_ma[hh - s, idx_tgt, :]
                c_shocks[m_i, hh, :] += 100.0 * (M_hs @ A0_inv) * eps_path[s, :]
                p_vec = C_exo[:, bvar_m.PENS_EXO_IDX] * x_path[s, bvar_m.PENS_EXO_IDX] + C_exo[:, bvar_m.PENS_L1_EXO_IDX] * x_path[s, bvar_m.PENS_L1_EXO_IDX]
                f_vec = C_exo[:, idx_fdem] * x_path[s, idx_fdem]
                c_pens[m_i, hh] += 100.0 * float(M_hs @ p_vec)
                c_fdem[m_i, hh] += 100.0 * float(M_hs @ f_vec)
                c_seas[m_i, hh] += 100.0 * float(M_hs @ (C_exo @ x_path[s] - p_vec - f_vec))

    w = np.median(fevd8_d, axis=0)
    # Uzun dönem dengesi 0 olan OGAP (idx=3) ve OIL (idx=0) denge enflasyonundan sabit pay almaz;
    # yalnızca kendi dinamik şoklarıyla katkı verirler.
    w[0] = 0.0
    w[bvar_m.IDX_OGAP] = 0.0
    w = w / max(float(np.sum(w)), 1e-15)
    base = np.mean(c_base, axis=0)
    sh = np.mean(c_shocks, axis=0)

    qoq_df = pd.DataFrame({
        "Donem": quarters,
        f"{target}_Mean_pct": np.mean(tgt_tot, axis=0),
        "Kur_BASKET": sh[:, 2] + base * w[2],
        "Ucret_WAGE": sh[:, 4] + base * w[4],
        "Cikti_Acigi_OGAP": sh[:, 3] + base * w[3],
        "Hizmet_SERV": sh[:, 9] + base * w[9],
        "Gida_TemelMal": sh[:, 7] + sh[:, 8] + base * (w[7] + w[8]),
        "Enerji_Yonetilen": sh[:, 5] + sh[:, 6] + base * (w[5] + w[6]),
        "Dis_Maliyet_OIL_IMP": sh[:, 0] + sh[:, 1] + base * (w[0] + w[1]),
        "Emekli_PENSION": np.mean(c_pens, axis=0),
        f"{target}_Atalet_Oz": sh[:, 10] + base * w[10] + np.mean(c_seas, axis=0),
        "Dis_Talep_FDEM": np.mean(c_fdem, axis=0),
    })

    # Çeyreksel Frekansta Yıllık (YoY %, 4 çeyrek bileşik, kesin toplamsal) ayrıştırma yardımcısı
    def _to_yoy(df_q: pd.DataFrame) -> pd.DataFrame:
        comp_cols = [c for c in df_q.columns if c not in ("Donem", f"{target}_Mean_pct")]
        yoy_rows = []
        q_rates = df_q[f"{target}_Mean_pct"].to_numpy(float)
        for i in range(3, H_f):
            yoy_tot = 100.0 * (float(np.prod(1.0 + q_rates[i - 3 : i + 1] / 100.0)) - 1.0)
            lin_sum = float(np.sum(q_rates[i - 3 : i + 1]))
            kappa = (yoy_tot / lin_sum) if abs(lin_sum) > 1e-6 else 1.0
            row_y = {"Donem": quarters[i], f"{target}_YoY_pct": yoy_tot}
            for c in comp_cols:
                row_y[c] = kappa * float(np.sum(df_q[c].iloc[i - 3 : i + 1]))
            yoy_rows.append(row_y)
        return pd.DataFrame(yoy_rows)

    pure_qoq_df = pd.DataFrame({
        "Donem": quarters,
        f"{target}_Mean_pct": np.mean(tgt_tot, axis=0),
        "Villani_Denge_Baslangic": base,
        "Kur_BASKET": sh[:, 2],
        "Ucret_WAGE": sh[:, 4],
        "Cikti_Acigi_OGAP": sh[:, 3],
        "Hizmet_SERV": sh[:, 9],
        "Gida_TemelMal": sh[:, 7] + sh[:, 8],
        "Enerji_Yonetilen": sh[:, 5] + sh[:, 6],
        "Dis_Maliyet_OIL_IMP": sh[:, 0] + sh[:, 1],
        "Emekli_PENSION": np.mean(c_pens, axis=0),
        f"{target}_Atalet_Oz": sh[:, 10] + np.mean(c_seas, axis=0),
        "Dis_Talep_FDEM": np.mean(c_fdem, axis=0),
    })

    return qoq_df, _to_yoy(qoq_df), pure_qoq_df, _to_yoy(pure_qoq_df)


def run_joint_simulation(
    bvar_post: dict,
    tvp_post: dict | None,
    hist_sub: pd.DataFrame,
    reconciled_q_pct: pd.DataFrame,
    index_pension: bool = True,
    run_tvp: bool = True,
    target: str = "CORED",
) -> dict:
    """BVARX-SVO (CORED v1 veya CPI v2) (+ CORED için isteğe bağlı Ortho3 TVP-Phillips) koşullu/koşulsuz simülasyonu."""
    endo_names = get_endo_names(target)
    hist_fdem_mean_dec = float(hist_sub["FDEM"].mean())

    df_cond_dec = reconciled_q_pct.copy()
    for c in endo_names:
        if c in df_cond_dec.columns:
            df_cond_dec[c] = pd.to_numeric(df_cond_dec[c], errors="coerce") / 100.0
        else:
            df_cond_dec[c] = np.nan

    for exo_c in ["PENSION", "FDEM"]:
        if exo_c in df_cond_dec.columns:
            df_cond_dec[exo_c] = pd.to_numeric(df_cond_dec[exo_c], errors="coerce") / 100.0
        else:
            df_cond_dec[exo_c] = np.nan

    sim_fn = cpi_m.simulate_bvar_cpi_conditional if target == "CPI" else f30.simulate_bvar_conditional_2030
    df_cond_nopens = df_cond_dec.copy()
    df_cond_nopens["PENSION"] = np.nan

    import os
    from concurrent.futures import ThreadPoolExecutor

    n_workers = max(2, os.cpu_count() or 2)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        f_main = pool.submit(
            sim_fn, bvar_post, df_cond_dec, index_pension=index_pension, default_fdem=hist_fdem_mean_dec, seed=2026
        )
        f_nopens = pool.submit(
            sim_fn, bvar_post, df_cond_nopens, index_pension=False, default_fdem=hist_fdem_mean_dec, seed=2026
        )
        res_bvar = f_main.result()
        res_nopens = f_nopens.result()

    q_bvar = res_bvar["quarterly"].copy()
    q_bvar[f"{target}_NoPens_Med_pct"] = res_nopens["quarterly"][f"{target}_Med_pct"]
    ann_bvar = res_bvar["annual"].copy()
    ann_bvar["NoPens_Med_pct"] = res_nopens["annual"]["Medyan_pct"]

    quarters = df_cond_dec["Donem"].astype(str).str.upper().tolist()
    all_fc = res_bvar["all_endo"]

    # Kara & Sarıkaya (2021) Tam-18 Kalman TVP-Phillips (Test-2) opsiyonel simülasyon (HEM CORED HEM CPI!)
    tvp_q_df = None
    tvp_decomp_df = None
    if run_tvp and tvp_post is not None:
        meta = tvp_post["meta"]
        bvar_piv = all_fc.pivot(index="Donem", columns="Degisken", values="Med_pct") / 100.0
        df_sc = pd.DataFrame({"Donem": quarters})
        for col in endo_names:
            vals = []
            for i, q in enumerate(quarters):
                vc = df_cond_dec.loc[i, col]
                vals.append(float(vc) if pd.notna(vc) else float(bvar_piv.loc[q, col]))
            df_sc[col] = vals
        df_sc["CONST"] = 1.0
        df_sc["TARGET"] = df_sc[target].to_numpy(float)
        df_sc["TARGET_L1"] = [float(meta["last_target"])] + df_sc["TARGET"].iloc[:-1].tolist()

        # Emekli (Excess6M): index_pension=True ise saf reel artış = 0.0; aksi halde nominal - 6A enflasyon
        if index_pension:
            df_sc["PENS_EX6"] = 0.0
        else:
            pens_nom = q_bvar["PENSION_Implied_Med_pct"].to_numpy(float) / 100.0
            tgt_path = df_sc["TARGET"].to_numpy(float)
            prev_t = float(meta["last_target"])
            ex6 = np.zeros(len(quarters))
            for i, q in enumerate(quarters):
                if q.endswith("Q1") or q.endswith("Q3"):
                    t_m1 = prev_t if i == 0 else tgt_path[i - 1]
                    t_m2 = prev_t if i < 2 else tgt_path[i - 2]
                    inf6m = (1.0 + t_m1) * (1.0 + t_m2) - 1.0
                    ex6[i] = pens_nom[i] - inf6m
                else:
                    ex6[i] = pens_nom[i]
            df_sc["PENS_EX6"] = ex6

        # BASKET t-1..t-4, OIL t-1, IMPORT_RAW t-1, WAGE_MA4
        b_hist = list(meta["last_4_basket"]) + df_sc["BASKET"].tolist()
        for l in range(1, 5):
            df_sc[f"BASKET_L{l}"] = [b_hist[4 + i - l] for i in range(len(quarters))]
        df_sc["OIL_L1"] = [float(meta["last_1_oil"])] + df_sc["OIL"].iloc[:-1].tolist()
        df_sc["IMPORT_RAW"] = df_sc["IMPORT"].to_numpy(float)
        df_sc["IMPORT_RAW_L1"] = [float(meta["last_1_import_raw"])] + df_sc["IMPORT_RAW"].iloc[:-1].tolist()
        w_hist = list(meta["last_3_wage"]) + df_sc["WAGE"].tolist()
        df_sc["WAGE_MA4"] = [float(np.mean(w_hist[i : i + 4])) for i in range(len(quarters))]

        df_sc["D18Q3"] = 0.0
        df_sc["D18Q4"] = 0.0
        for dc in ["DUMCOV1", "DUMCOV2", "DUMCOV3", "DUMCOV4"]:
            df_sc[dc] = 0.0
        df_sc["S_Q1"] = [0.75 if q.endswith("Q1") else -0.25 for q in quarters]
        df_sc["S_Q2"] = [0.75 if q.endswith("Q2") else -0.25 for q in quarters]
        df_sc["S_Q3"] = [0.75 if q.endswith("Q3") else -0.25 for q in quarters]

        df_sc = tvp_m.apply_stage1_test2(df_sc, tvp_post["stage1_betas"], prev_import_noil=float(meta["last_import_noil"]))

        tgt_cond = df_cond_dec[target].to_numpy(float)
        free_idxs = np.where(np.isnan(tgt_cond))[0]
        start_dyn = int(free_idxs[0]) if len(free_idxs) > 0 else len(quarters)

        tvp_med = 100.0 * df_sc[target].to_numpy(float).copy()
        tvp_p16 = tvp_med.copy()
        tvp_p84 = tvp_med.copy()
        tvp_p05 = tvp_med.copy()
        tvp_p95 = tvp_med.copy()

        if start_dyn < len(quarters):
            last_y = float(meta["last_target"]) if start_dyn == 0 else float(df_sc.loc[start_dyn - 1, target])
            sub_dyn = df_sc.iloc[start_dyn:].reset_index(drop=True)
            fc_t = tvp_m.forecast_dynamic_with_decomposition(
                tvp_post, sub_dyn, last_y=last_y, n_sim=1500, seed=2026
            )
            tvp_med[start_dyn:] = fc_t["med"]
            tvp_p16[start_dyn:] = fc_t["p16"]
            tvp_p84[start_dyn:] = fc_t["p84"]
            tvp_p05[start_dyn:] = fc_t["p05"]
            tvp_p95[start_dyn:] = fc_t["p95"]
            tvp_decomp_df = fc_t["decomp_df"]

        tvp_q_df = pd.DataFrame({
            "Donem": quarters,
            "TVP_Med_pct": tvp_med,
            "TVP_P16_pct": tvp_p16,
            "TVP_P84_pct": tvp_p84,
            "TVP_P05_pct": tvp_p05,
            "TVP_P95_pct": tvp_p95,
        })
        q_bvar = q_bvar.merge(tvp_q_df, on="Donem", how="left")

        tvp_ann_vals = []
        for yr in ann_bvar["Yil"].tolist():
            sy = tvp_q_df[tvp_q_df["Donem"].str.startswith(str(yr))]
            tvp_ann_vals.append(100.0 * (float(np.prod(1.0 + sy["TVP_Med_pct"].to_numpy(float) / 100.0)) - 1.0))
        ann_bvar["Ortho3_TVP_pct"] = tvp_ann_vals
        ann_bvar["Fark_TVP_minus_BVAR_yp"] = ann_bvar["Ortho3_TVP_pct"] - ann_bvar["Medyan_pct"]

    h_tail = hist_sub.tail(min(len(hist_sub), 16)).copy()
    disp_start = str(h_tail["date"].iloc[min(3, len(h_tail) - 1)]).upper()

    yoy_rows = []
    for v in endo_names:
        hv = h_tail[["date", v]].copy()
        hv["Donem"] = hv["date"].astype(str).str.upper()
        hv["Med_pct"] = 100.0 * hv[v]
        hv["P16_pct"] = hv["Med_pct"]
        hv["P84_pct"] = hv["Med_pct"]
        hv["Tur"] = "Gerçekleşen"

        fv = all_fc[all_fc["Degisken"] == v][["Donem", "Med_pct", "P16_pct", "P84_pct"]].copy()
        fv["Tur"] = "Simülasyon"
        comb = pd.concat([hv[["Donem", "Med_pct", "P16_pct", "P84_pct", "Tur"]], fv], ignore_index=True)

        for col in ["Med_pct", "P16_pct", "P84_pct"]:
            r = comb[col].to_numpy(float) / 100.0
            comb[f"YoY_{col}"] = [
                np.nan if i < 3 else (
                    100.0 * float(np.mean(r[i - 3 : i + 1]))
                    if v == "OGAP"
                    else 100.0 * (float(np.prod(1.0 + r[i - 3 : i + 1])) - 1.0)
                )
                for i in range(len(r))
            ]
        comb["Degisken"] = v
        yoy_rows.append(comb[comb["Donem"] >= disp_start])

    yoy_all = pd.concat(yoy_rows, ignore_index=True)

    tvp_yoy_df = None
    if tvp_q_df is not None:
        hc = h_tail[["date", target]].copy()
        hc["Donem"] = hc["date"].astype(str).str.upper()
        hc["TVP_Med_pct"] = 100.0 * hc[target]
        hc["TVP_P16_pct"] = hc["TVP_Med_pct"]
        hc["TVP_P84_pct"] = hc["TVP_Med_pct"]
        ct = pd.concat([hc[["Donem", "TVP_Med_pct", "TVP_P16_pct", "TVP_P84_pct"]], tvp_q_df[["Donem", "TVP_Med_pct", "TVP_P16_pct", "TVP_P84_pct"]]], ignore_index=True)
        for col in ["TVP_Med_pct", "TVP_P16_pct", "TVP_P84_pct"]:
            r = ct[col].to_numpy(float) / 100.0
            ct[f"YoY_{col}"] = [np.nan if i < 3 else 100.0 * (float(np.prod(1.0 + r[i - 3 : i + 1])) - 1.0) for i in range(len(r))]
        tvp_yoy_df = ct[ct["Donem"] >= disp_start].reset_index(drop=True)

    qoq_piv = all_fc.pivot(index="Donem", columns="Degisken", values="Med_pct")[endo_names]
    yoy_piv = yoy_all[yoy_all["Donem"].isin(quarters)].pivot(index="Donem", columns="Degisken", values="YoY_Med_pct")[endo_names]

    yrs_sim = sorted(list({q[:4] for q in quarters}))
    ann_all_rows = []
    for yr in yrs_sim:
        qs_y = [q for q in quarters if q.startswith(yr)]
        row_a = {"Yil": int(yr)}
        for v in endo_names:
            vals = qoq_piv.loc[qs_y, v].to_numpy(float) / 100.0
            row_a[v] = 100.0 * float(np.mean(vals)) if v == "OGAP" else 100.0 * (float(np.prod(1.0 + vals)) - 1.0)
        p_y = q_bvar.loc[q_bvar["Donem"].isin(qs_y), "PENSION_Implied_Med_pct"].to_numpy(float) / 100.0
        f_y = q_bvar.loc[q_bvar["Donem"].isin(qs_y), "FDEM_Used_pct"].to_numpy(float) / 100.0
        row_a["PENSION"] = 100.0 * (float(np.prod(1.0 + p_y)) - 1.0)
        row_a["FDEM"] = 100.0 * (float(np.prod(1.0 + f_y)) - 1.0)
        ann_all_rows.append(row_a)
    ann_all_endo_df = pd.DataFrame(ann_all_rows)

    cond_report = reconciled_q_pct.copy()
    cond_report["PENSION_Uygulanan_pct"] = q_bvar["PENSION_Implied_Med_pct"].to_numpy(float)
    cond_report["FDEM_Uygulanan_pct"] = q_bvar["FDEM_Used_pct"].to_numpy(float)

    macro_dc_qoq, macro_dc_yoy, pure_dc_qoq, pure_dc_yoy = compute_macro_shock_forecast_decomp(
        bvar_post, hist_sub, df_cond_dec, index_pension=index_pension, target=target, max_draws=500, seed=2026
    )

    return {
        "target": target,
        "q_target": q_bvar,
        "ann_target": ann_bvar,
        "q_cored": q_bvar,
        "ann_cored": ann_bvar,
        "bvar_decomp": res_bvar["decomp"],
        "macro_decomp_qoq": macro_dc_qoq,
        "macro_decomp_yoy": macro_dc_yoy,
        "pure_decomp_qoq": pure_dc_qoq,
        "pure_decomp_yoy": pure_dc_yoy,
        "tvp_decomp": tvp_decomp_df,
        "yoy_all": yoy_all,
        "tvp_yoy": tvp_yoy_df,
        "qoq_piv": qoq_piv,
        "yoy_piv": yoy_piv,
        "ann_all_endo": ann_all_endo_df,
        "cond_used_pct": cond_report,
        "hist_fdem_mean_pct": 100.0 * hist_fdem_mean_dec,
        "run_tvp": bool(run_tvp and tvp_q_df is not None),
    }


def _style_ws(ws, title: str) -> None:
    navy = PatternFill("solid", fgColor="072146")
    zebra = PatternFill("solid", fgColor="F4F6F9")
    thin = Side(border_style="thin", color="D0D7DE")
    brd = Border(left=thin, right=thin, top=thin, bottom=thin)

    ws.insert_rows(1)
    ws.cell(row=1, column=1, value=title).font = Font(name="Calibri", size=12, bold=True, color="072146")
    for cell in ws[2]:
        cell.fill = navy
        cell.font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = brd
    for r in range(3, ws.max_row + 1):
        for c in range(1, ws.max_column + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = Font(name="Calibri", size=10)
            cell.border = brd
            if r % 2 == 0:
                cell.fill = zebra
            if isinstance(cell.value, float):
                cell.number_format = "0.00"
    for c in range(1, ws.max_column + 1):
        cl = get_column_letter(c)
        ml = max((len(str(ws.cell(row=r, column=c).value or "")) for r in range(2, ws.max_row + 1)), default=10)
        ws.column_dimensions[cl].width = min(max(ml + 3, 12), 28)
    ws.freeze_panes = "B3"


def build_simulation_excel(sim_res: dict) -> bytes:
    """Kullanıcının çalıştırdığı simülasyona (CORED v1 veya CPI v2) özel 7/8 sayfalık kurumsal Excel raporunu üretir."""
    tgt = sim_res.get("target", "CORED")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        sim_res["ann_target"].round(2).to_excel(writer, sheet_name=f"1_Yillik_{tgt}_Ozet", index=False)
        sim_res["q_target"].round(2).to_excel(writer, sheet_name=f"2_{tgt}_Ceyreklik_QoQ", index=False)
        sim_res["ann_all_endo"].round(2).to_excel(writer, sheet_name="3_Tum_Degiskenler_Yillik", index=False)
        sim_res["qoq_piv"].reset_index().round(2).to_excel(writer, sheet_name="4_Tum_Degiskenler_QoQ", index=False)
        sim_res["yoy_piv"].reset_index().round(2).to_excel(writer, sheet_name="5_Tum_Degiskenler_YoY", index=False)
        sim_res["bvar_decomp"].round(2).to_excel(writer, sheet_name="6_BVAR_Sepet_Ayristirma", index=False)
        if sim_res.get("macro_decomp_yoy") is not None and not sim_res["macro_decomp_yoy"].empty:
            sim_res["macro_decomp_yoy"].round(2).to_excel(writer, sheet_name="6B_Makro_Ayristirma_YoY", index=False)
        if sim_res.get("macro_decomp_qoq") is not None and not sim_res["macro_decomp_qoq"].empty:
            sim_res["macro_decomp_qoq"].round(2).to_excel(writer, sheet_name="6C_Makro_Ayristirma_QoQ", index=False)
        if sim_res["tvp_decomp"] is not None:
            sim_res["tvp_decomp"].round(2).to_excel(writer, sheet_name="7_TVP_Tahmin_Ayristirma", index=False)
        sim_res["cond_used_pct"].round(2).to_excel(writer, sheet_name="8_Kullanilan_Kosullar", index=False)

        wb = writer.book
        for sname in wb.sheetnames:
            _style_ws(wb[sname], f"Simülasyon Çıktısı ({tgt}) — {sname}")
    return buf.getvalue()


def build_scenario_comparison_excel(
    scenarios: dict[str, dict],
    base_name: str,
    target: str = "CORED",
) -> bytes:
    """Seçili birden fazla senaryonun yıllık, QoQ, YoY ve tüm değişken karşılaştırmalarını tek Excel'de üretir."""
    names = list(scenarios.keys())
    ann_df = pd.DataFrame({"Yil": scenarios[names[0]]["ann_target"]["Yil"].tolist()})
    for nm in names:
        ann_df[f"{nm} (%)"] = scenarios[nm]["ann_target"]["Medyan_pct"].to_numpy(float)
    if base_name in scenarios:
        base_vals = scenarios[base_name]["ann_target"]["Medyan_pct"].to_numpy(float)
        for nm in names:
            if nm != base_name:
                ann_df[f"{nm} - {base_name} (yp)"] = ann_df[f"{nm} (%)"].to_numpy(float) - base_vals

    qoq_df = pd.DataFrame({"Donem": scenarios[names[0]]["q_target"]["Donem"].tolist()})
    for nm in names:
        qoq_df[f"{nm} (QoQ %)"] = scenarios[nm]["q_target"][f"{target}_Med_pct"].to_numpy(float)

    yoy_base = scenarios[names[0]]["yoy_all"]
    yoy_t0 = yoy_base[yoy_base["Degisken"] == target][["Donem"]].reset_index(drop=True)
    for nm in names:
        yt = scenarios[nm]["yoy_all"]
        yt = yt[yt["Degisken"] == target][["Donem", "YoY_Med_pct"]].rename(columns={"YoY_Med_pct": f"{nm} (YoY %)"})
        yoy_t0 = yoy_t0.merge(yt, on="Donem", how="left")

    all_endo_list = []
    for nm in names:
        ae = scenarios[nm]["ann_all_endo"].copy()
        ae.insert(0, "Senaryo", nm)
        all_endo_list.append(ae)
    all_endo_comb = pd.concat(all_endo_list, ignore_index=True)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        ann_df.round(2).to_excel(writer, sheet_name="1_Yillik_Karsilastirma", index=False)
        qoq_df.round(2).to_excel(writer, sheet_name="2_Ceyreklik_QoQ_Kars", index=False)
        yoy_t0.round(2).to_excel(writer, sheet_name="3_Ceyreksel_YoY_Kars", index=False)
        all_endo_comb.round(2).to_excel(writer, sheet_name="4_Tum_Degiskenler_Yillik", index=False)
        wb = writer.book
        for sname in wb.sheetnames:
            _style_ws(wb[sname], f"Senaryo Karşılaştırması ({target}) — {sname}")
    return buf.getvalue()
