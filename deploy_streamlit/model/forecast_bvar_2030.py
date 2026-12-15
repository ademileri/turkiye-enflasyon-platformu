"""Nihai BVARX-SVO (Villani Mean-Adjusted) — 2026Q1–2030Q4 Koşullu (Waggoner-Zha) Projeksiyonu.

Özellikler:
  1) data/conditional_2026_2030.xlsx dosyasını güncel EVDS + MVF_Genis_Issizlik + OIL verileriyle oluşturur
     (veya mevcut dosya düzenlendiyse doğrudan ondan okur).
  2) Bilinen 2026 gerçekleşmelerini (OIL, IMPORT, BASKET, OGAP, WAGE, ENERGCPI, FOOD, SERV)
     Waggoner-Zha kesin Cholesky koşullu simülasyonuyla modele besler; boş bırakılan hücreler serbest tahmin edilir.
  3) d_PENSION_BILL_RAW: Q1 ve Q3 çeyreklerinde modelin kendi ima ettiği geriye dönük 6 aylık CORED enflasyonu
     (R2 dengesi %4.8/çeyrek'ten sapma olarak).
  4) FDEM: conditional_2026_2030.xlsx'ten (varsayılan +%0.5/çeyrek, denge %0.5'ten sapma = 0).
  5) Yapısal Cholesky (eşanlı t + gecikmeli t-1, t-2 + Villani açılımlı) kesin tahmin ayrıştırması üretir.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bvarx_svo_core as m

OUT_DIR = m.PROJ_DIR / "outputs"
PLOT_DATA_DIR = OUT_DIR / "plot_data"
POST_PATH = OUT_DIR / "final_model_posterior.npz"
COND_XLSX = m.PROJ_DIR / "data" / "conditional_2026_2030.xlsx"
GUNCEL_XLSX = OUT_DIR / "guncel_makro_veriler_2026.xlsx"

OIL_2026 = {
    "2026Q1": 0.226984127,
    "2026Q2": 0.248382924,
    "2026Q3": -0.052331606,
    "2026Q4": 0.126298524,
}


def build_conditional_excel() -> pd.DataFrame:
    """data/conditional_2026_2030.xlsx dosyasını güncel 2026 gerçekleşmeleriyle oluşturur."""
    quarters = [f"{yr}Q{q}" for yr in range(2026, 2031) for q in range(1, 5)]
    df_c = pd.DataFrame({"Donem": quarters})
    for col in m.ENDO_NAMES:
        df_c[col] = np.nan
    df_c["FDEM"] = 0.005  # +%0.5/çeyrek

    # 1) OIL (2026Q1–2026Q4)
    for q, val in OIL_2026.items():
        df_c.loc[df_c["Donem"] == q, "OIL"] = val

    # 2) EVDS güncel log-fark serileri (BASKET, WAGE, IMPORT, ENERGCPI, FOOD, SERV)
    if GUNCEL_XLSX.exists():
        g_df = pd.read_excel(GUNCEL_XLSX, sheet_name="1_Model_Girdi_LogFark")
        g_df["Donem"] = g_df["Donem"].astype(str).str.upper()
        for col in ["BASKET", "WAGE", "IMPORT", "ENERGCPI", "FOOD", "SERV"]:
            if col in g_df.columns:
                mp = dict(zip(g_df["Donem"], g_df[col]))
                for q in ["2026Q1", "2026Q2", "2026Q3", "2026Q4"]:
                    if q in mp and pd.notna(mp[q]):
                        df_c.loc[df_c["Donem"] == q, col] = float(mp[q])

    # 3) MVF_Genis_Issizlik OGAP (2026Q1–2026Q3)
    mvf = pd.read_csv(m.MVF_PATH)
    mvf["Donem"] = mvf["Tarih"].str.replace("-", "", regex=False).str.upper()
    mvf_mp = dict(zip(mvf["Donem"], mvf["MVF_Genis_Issizlik"] / 100.0))
    for q in ["2026Q1", "2026Q2", "2026Q3", "2026Q4"]:
        if q in mvf_mp and pd.notna(mvf_mp[q]):
            df_c.loc[df_c["Donem"] == q, "OGAP"] = float(mvf_mp[q])

    with pd.ExcelWriter(COND_XLSX, engine="openpyxl") as writer:
        df_c.to_excel(writer, sheet_name="conditional", index=False)
    print(f"[OK] Conditional Excel oluşturuldu: {COND_XLSX}")
    return df_c


def simulate_bvar_conditional_2030(
    posterior: dict,
    df_cond: pd.DataFrame,
    index_pension: bool = True,
    default_fdem: float = 0.00534,
    p: int = 2,
    seed: int = 2026,
) -> dict:
    """Waggoner-Zha kesin Cholesky koşullu + kullanıcı veya 6A endeksli PENSION + kullanıcı veya tarihsel ortalama FDEM simülasyonu."""
    rng = np.random.default_rng(seed)
    B_all = posterior["B"]           # (R, n, n*p + k_exo)
    Atri_all = posterior["Atri"]     # (R, n, n)
    Psi_all = posterior["Psi_mat"]   # (R, n, 2)
    h_last = posterior["h_last"]     # (R, n)
    mu_h = posterior["mu_h"]         # (R, n)
    phi = posterior["phi"]           # (R, n)
    sig2_h = posterior["sig2_h"]     # (R, n)
    Y_last_p = posterior["Y_last_p"] # (p, n)
    D_last_p = posterior["D_last_p"] # (p, 2)

    quarters = df_cond["Donem"].astype(str).str.upper().tolist()
    Y_cond = df_cond[m.ENDO_NAMES].to_numpy(float)  # NaN -> serbest, sayı -> koşullu!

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
    idx_cored = m.ENDO_NAMES.index("CORED")
    idx_fdem = m.EXO_NAMES.index("FDEM")
    idx_pens = m.PENS_EXO_IDX
    idx_pens_l1 = m.PENS_L1_EXO_IDX
    idx_dum23 = m.DUM2023Q1_EXO_IDX
    idx_sq1 = m.EXO_NAMES.index("S_Q1")
    idx_sq2 = m.EXO_NAMES.index("S_Q2")
    idx_sq3 = m.EXO_NAMES.index("S_Q3")
    k_exo = len(m.EXO_NAMES)
    n_lags = n * p
    init_pens_dev = float(posterior["last_pens_dev"][0]) if "last_pens_dev" in posterior else (0.005 - m.PENSION_EQ_MEAN_R2)

    Y_sim = np.zeros((R, H_f, n))
    PENS_sim = np.zeros((R, H_f))

    dc_const  = np.zeros((R, H_f))
    dc_by_var = np.zeros((R, H_f, n))
    dc_pens   = np.zeros((R, H_f))
    dc_fdem   = np.zeros((R, H_f))
    dc_seas   = np.zeros((R, H_f))

    D_r2 = np.array([0.0, 1.0])

    for r in range(R):
        B = B_all[r]
        A_0 = Atri_all[r]
        Psi = Psi_all[r]
        mu_r2 = Psi @ D_r2

        # Yapısal Cholesky Form (eşanlı t + gecikmeli t-1, t-2 + Villani açılımlı)
        B_str = A_0 @ B
        a_contemp = -A_0[idx_cored, :].copy()
        a_contemp[idx_cored] = 0.0
        phi1_s = B_str[idx_cored, :n]
        phi2_s = B_str[idx_cored, n:2*n]
        gamma_s = B_str[idx_cored, n_lags:]
        c_str = float(mu_r2[idx_cored] - float((a_contemp + phi1_s + phi2_s) @ mu_r2))

        Y_hist = [Y_last_p[i].copy() for i in range(p)]
        Y_tilde_hist = [Y_last_p[i] - Psi @ D_last_p[i] for i in range(p)]
        h_cur = h_last[r].copy()
        sig_h = np.sqrt(np.maximum(sig2_h[r], 1e-10))
        prev_pens_dev = init_pens_dev

        for hh, q in enumerate(quarters):
            q_low = q.lower()
            x_exo = np.zeros(k_exo)
            x_exo[idx_fdem] = fdem_vec[hh] - m.FDEM_EQ_MEAN
            x_exo[idx_sq1] = (1.0 if q_low.endswith("q1") else 0.0) - 0.25
            x_exo[idx_sq2] = (1.0 if q_low.endswith("q2") else 0.0) - 0.25
            x_exo[idx_sq3] = (1.0 if q_low.endswith("q3") else 0.0) - 0.25

            is_hike_q = q_low.endswith("q1") or q_low.endswith("q3")
            infl_6m = (
                max(float((1.0 + Y_hist[-1][idx_cored]) * (1.0 + Y_hist[-2][idx_cored]) - 1.0), 0.0)
                if is_hike_q
                else 0.0
            )
            if np.isfinite(pens_cond[hh]):
                # Kullanıcı açık nominal PENSION koşulu verdi -> 6A enflasyon üstü saf reel fark (Excess6M)
                p_val = float(pens_cond[hh])
                x_exo[idx_pens] = p_val - infl_6m
                PENS_sim[r, hh] = p_val
            elif index_pension and is_hike_q:
                # Yasal 6A enflasyon endekslemesi => Excess6M = 0.0
                x_exo[idx_pens] = 0.0
                PENS_sim[r, hh] = infl_6m
            else:
                x_exo[idx_pens] = 0.0 - infl_6m
                PENS_sim[r, hh] = 0.0

            x_exo[idx_pens_l1] = prev_pens_dev
            x_exo[idx_dum23] = 0.0
            prev_pens_dev = x_exo[idx_pens]

            lags = np.concatenate([Y_tilde_hist[-l] for l in range(1, p + 1)])
            z_row = np.concatenate([lags, x_exo])
            yhat_tilde = B @ z_row

            h_cur = mu_h[r] + phi[r] * (h_cur - mu_h[r]) + sig_h * rng.standard_normal(n)
            h_cur = np.clip(h_cur, -12.0, 2.0)
            sd_vec = np.exp(0.5 * h_cur)

            # Satır satır kesin Waggoner-Zha Cholesky koşullu çekim
            e_vec = np.zeros(n)
            for ii in range(n):
                if not np.isnan(Y_cond[hh, ii]):
                    e_vec[ii] = (Y_cond[hh, ii] - mu_r2[ii]) - yhat_tilde[ii]
                else:
                    cond_shift = -float(A_0[ii, :ii] @ e_vec[:ii]) if ii > 0 else 0.0
                    e_vec[ii] = cond_shift + sd_vec[ii] * rng.standard_normal()

            y_tilde_new = yhat_tilde + e_vec
            y_new = mu_r2 + y_tilde_new

            dc_const[r, hh]  = 100.0 * c_str
            dc_by_var[r, hh] = 100.0 * (a_contemp * y_new + phi1_s * Y_hist[-1] + phi2_s * Y_hist[-2])
            dc_pens[r, hh]   = 100.0 * float(gamma_s[idx_pens] * x_exo[idx_pens])
            dc_fdem[r, hh]   = 100.0 * float(gamma_s[idx_fdem] * x_exo[idx_fdem])
            dc_seas[r, hh]   = 100.0 * float(
                gamma_s[idx_sq1] * x_exo[idx_sq1]
                + gamma_s[idx_sq2] * x_exo[idx_sq2]
                + gamma_s[idx_sq3] * x_exo[idx_sq3]
            )

            Y_sim[r, hh] = y_new
            Y_hist.append(y_new)
            Y_tilde_hist.append(y_tilde_new)

    cored_draws = Y_sim[:, :, idx_cored]

    all_endo_rows = []
    for j, vname in enumerate(m.ENDO_NAMES):
        v_draws = 100.0 * Y_sim[:, :, j]
        for hh, q in enumerate(quarters):
            all_endo_rows.append({
                "Degisken": vname,
                "Donem": q,
                "Med_pct": float(np.median(v_draws[:, hh])),
                "P16_pct": float(np.percentile(v_draws[:, hh], 16)),
                "P84_pct": float(np.percentile(v_draws[:, hh], 84)),
                "P05_pct": float(np.percentile(v_draws[:, hh], 5)),
                "P95_pct": float(np.percentile(v_draws[:, hh], 95)),
            })

    i_oil, i_imp, i_bsk = m.ENDO_NAMES.index("OIL"), m.ENDO_NAMES.index("IMPORT"), m.ENDO_NAMES.index("BASKET")
    i_og, i_wg, i_adm = m.ENDO_NAMES.index("OGAP"), m.ENDO_NAMES.index("WAGE"), m.ENDO_NAMES.index("ADMPRIC")
    i_ene, i_fd, i_bg, i_srv = m.ENDO_NAMES.index("ENERGCPI"), m.ENDO_NAMES.index("FOOD"), m.ENDO_NAMES.index("BASICGOOD"), m.ENDO_NAMES.index("SERV")

    decomp_df = pd.DataFrame({
        "Donem": quarters,
        "CORED_Mean_pct": 100.0 * np.mean(cored_draws, axis=0),
        "CORED_Med_pct": 100.0 * np.median(cored_draws, axis=0),
        "Saf_Sabit_c": np.mean(dc_const, axis=0),
        "CORED_Ataleti": np.mean(dc_by_var[:, :, idx_cored], axis=0),
        "Kur_BASKET": np.mean(dc_by_var[:, :, i_bsk], axis=0),
        "Ucret_WAGE": np.mean(dc_by_var[:, :, i_wg], axis=0),
        "Hizmet_SERV": np.mean(dc_by_var[:, :, i_srv], axis=0),
        "TemelMal_BASICGOOD": np.mean(dc_by_var[:, :, i_bg], axis=0),
        "Gida_FOOD": np.mean(dc_by_var[:, :, i_fd], axis=0),
        "Enerji_ve_Yonetilen": np.mean(dc_by_var[:, :, i_ene] + dc_by_var[:, :, i_adm], axis=0),
        "Dis_Maliyet_ve_OGAP": np.mean(dc_by_var[:, :, i_oil] + dc_by_var[:, :, i_imp] + dc_by_var[:, :, i_og], axis=0),
        "Emekli_PENSION": np.mean(dc_pens, axis=0),
        "FDEM_ve_Mevsimsellik": np.mean(dc_fdem + dc_seas, axis=0),
    })

    years = sorted(list({q[:4] for q in quarters}))
    ann_summary = []
    for yr in years:
        idxs = [i for i, q in enumerate(quarters) if q.startswith(yr)]
        ann_d = np.prod(1.0 + cored_draws[:, idxs], axis=1) - 1.0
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
        "CORED_Med_pct": 100.0 * np.median(cored_draws, axis=0),
        "CORED_P16_pct": 100.0 * np.percentile(cored_draws, 16, axis=0),
        "CORED_P84_pct": 100.0 * np.percentile(cored_draws, 84, axis=0),
        "CORED_P05_pct": 100.0 * np.percentile(cored_draws, 5, axis=0),
        "CORED_P95_pct": 100.0 * np.percentile(cored_draws, 95, axis=0),
        "PENSION_Implied_Med_pct": 100.0 * np.median(PENS_sim, axis=0),
        "FDEM_Used_pct": 100.0 * fdem_vec,
    })

    return {
        "quarterly": q_df,
        "annual": pd.DataFrame(ann_summary),
        "all_endo": pd.DataFrame(all_endo_rows),
        "decomp": decomp_df,
    }


def main() -> None:
    df_cond = build_conditional_excel()

    npz = np.load(POST_PATH, allow_pickle=False)
    posterior = {k: npz[k] for k in ["B", "Atri", "Psi_mat", "h_last", "mu_h", "phi", "sig2_h", "Y_last_p", "D_last_p"]}

    res_idx = simulate_bvar_conditional_2030(posterior, df_cond, index_pension=True, seed=2026)
    res_zero = simulate_bvar_conditional_2030(posterior, df_cond, index_pension=False, seed=2026)

    q_df = res_idx["quarterly"].copy()
    q_df["CORED_NoPens_Med_pct"] = res_zero["quarterly"]["CORED_Med_pct"]
    ann_df = res_idx["annual"].copy()
    ann_df["NoPens_Med_pct"] = res_zero["annual"]["Medyan_pct"]

    sub, _, _, _ = m.load_final_dataset()
    sub["OGAP"] = sub["OGAP_MVF_GENIS"]
    hist_sub = sub[sub["date"] >= "2023q1"].copy()
    hist_sub["Donem"] = hist_sub["date"].astype(str).str.upper()

    hist_all_rows = []
    for vname in m.ENDO_NAMES:
        for _, row in hist_sub.iterrows():
            hist_all_rows.append({
                "Degisken": vname,
                "Donem": row["Donem"],
                "Gercek_pct": 100.0 * float(row[vname]),
            })
    pd.DataFrame(hist_all_rows).to_csv(PLOT_DATA_DIR / "bvar_2030_hist_all_endo.csv", index=False)
    res_idx["all_endo"].to_csv(PLOT_DATA_DIR / "bvar_2030_all_endo.csv", index=False)
    res_idx["decomp"].to_csv(PLOT_DATA_DIR / "bvar_2030_decomp.csv", index=False)
    q_df.to_csv(PLOT_DATA_DIR / "bvar_2030_quarterly.csv", index=False)
    ann_df.to_csv(PLOT_DATA_DIR / "bvar_2030_annual.csv", index=False)
    hist_sub[["Donem"]].assign(
        CORED_pct=100.0 * hist_sub["CORED"],
        PENSION_pct=100.0 * hist_sub["d_PENSION_BILL_RAW"],
    ).to_csv(PLOT_DATA_DIR / "bvar_2030_hist.csv", index=False)

    print("\n=== NİHAİ BVARX-SVO 2026–2030 KOŞULLU YILLIK BİLEŞİK CORED PROJEKSİYONU ===")
    print("    (2026 gerçekleşmeleri koşullu + FDEM=%0.5 + 6 aylık endeksli PENSION)")
    print(ann_df.round(2).to_string(index=False))

    print("\n=== 2026 ÇEYREKLİK KOŞULLU CORED TAHMİNİ ===")
    print(q_df.head(8)[["Donem", "CORED_Med_pct", "CORED_P16_pct", "CORED_P84_pct", "PENSION_Implied_Med_pct", "CORED_NoPens_Med_pct"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
