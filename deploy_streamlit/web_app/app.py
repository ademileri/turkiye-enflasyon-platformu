"""Türkiye Enflasyon & Emekli Ödemeleri Modelleme Platformu — BBVA Research Kurumsal Arayüzü.

6 Ana Sekme:
  1. Modeller, Değişkenler & Doğrulama (Metodoloji, Villani Dengeleri, 2025–2026 OOS Backtest, TVP Katsayı Yolları)
  2. Geçişkenlikler & Varyans Ayrıştırması (BVAR 4Ç/8Ç vs Ortho3 TVP-Phillips, h=0..12 Eğrileri, FEVD + Tablolar)
  3. BVAR Etki-Tepki (IRF) Analizi (+10 yp Emekli Şoku + İnteraktif 10-Değişken Şok Simülatörü & Tablolar)
  4. Tarihsel Ayrıştırma (2005–2025 BVAR Yapısal Cholesky HD, BVAR Şok-Bazlı HD ve Ortho3 TVP-Phillips HD + Tablolar)
  5. Koşullu / Koşulsuz Tahmin & Model Fit (Fit Dönemi Seçici, Ortho3 TVP Opsiyonu, Yıllık+Çeyreklik Hibrit Koşul Editörü)
  6. Simülasyon Sonuçları, Tahmin Ayrıştırması & Excel (CORED QoQ/YoY, BVAR vs TVP, Tahmin Ayrıştırması, 9 Değişken QoQ/YoY/Yıllık, 8-Sayfa Excel İndir)
"""

from __future__ import annotations

import hashlib
import hmac
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import engine
import bvarx_svo_core as bvar_m

st.set_page_config(
    page_title="Türkiye Enflasyon Modelleme & Senaryo Platformu",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =============================================================================
# BBVA RESEARCH RENK PALETİ & TAM KONTRAST AÇIK TEMA CSS (BEYAZ YAZI SORUNSUZ)
# =============================================================================
BBVA_NAVY   = "#072146"
BBVA_BLUE   = "#1464A5"
BBVA_AQUA   = "#2DCCCD"
BBVA_SKY    = "#5BBEFF"
BBVA_ORANGE = "#D35400"
BBVA_GOLD   = "#F4D03F"
BBVA_GREEN  = "#1E8449"
BBVA_PURPLE = "#7D3C98"
BBVA_RED    = "#C0392B"
BBVA_SILVER = "#BDC3C7"
BBVA_BG     = "#F4F6F9"
BBVA_BORDER = "#DCE3EC"

DECOMP_PALETTE = {
    "Kur (BASKET)": BBVA_NAVY,
    "Ücret (WAGE)": BBVA_BLUE,
    "Hizmet (SERV)": BBVA_AQUA,
    "Temel Mal (BASICGOOD)": "#2E86C1",
    "Gıda (FOOD)": BBVA_GREEN,
    "Enerji + Yönetilen": BBVA_ORANGE,
    "Yönetilen (ADMPRIC)": BBVA_ORANGE,
    "Çıktı Açığı (OGAP)": "#117A65",
    "Dış Maliyet (OIL+IMP)": BBVA_PURPLE,
    "CORED Ataleti": BBVA_PURPLE,
    "CPI Ataleti": BBVA_PURPLE,
    "Emekli (PENSION)": BBVA_GOLD,
    "Saf Alt-Bileşen (u_E+u_F+u_S)": BBVA_RED,
    "Saf Sabit (c) + Diğer": BBVA_SILVER,
    "Sabit + Atalet + Diğer": BBVA_SILVER,
}

st.markdown(
    f"""
    <style>
      /* Ana sayfa zemini ve tipografi */
      .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
          background-color: {BBVA_BG} !important;
          color: {BBVA_NAVY} !important;
      }}
      .block-container {{
          padding-top: 1.2rem !important;
          padding-bottom: 2.5rem !important;
          max-width: 1340px !important;
      }}

      /* Tüm genel metin, başlık ve widget etiketlerinde yüksek kontrast koyu lacivert */
      h1, h2, h3, h4, h5, h6, p, li, label,
      [data-testid="stWidgetLabel"] p,
      [data-testid="stMarkdownContainer"] p,
      [data-testid="stCaptionContainer"] p,
      div[role="radiogroup"] label p,
      div[data-testid="stCheckbox"] label p,
      details summary p {{
          color: {BBVA_NAVY} !important;
      }}

      /* BBVA Kurumsal Başlık Şeridi (içi beyaz metin) */
      .bbva-header {{
          background: linear-gradient(90deg, #072146 0%, #0D3870 100%);
          padding: 1.25rem 1.75rem;
          border-radius: 6px;
          margin-bottom: 1.1rem;
          border-bottom: 3px solid {BBVA_AQUA};
      }}
      .bbva-header h1 {{
          margin: 0 !important;
          font-size: 1.42rem !important;
          font-weight: 600 !important;
          color: #FFFFFF !important;
      }}
      .bbva-header p {{
          margin: 0.3rem 0 0 0 !important;
          font-size: 0.88rem !important;
          color: #D6E8FA !important;
      }}

      /* BBVA Beyaz İçerik Kartları & KPI Kutuları */
      .bbva-card {{
          background-color: #FFFFFF;
          border: 1px solid {BBVA_BORDER};
          border-radius: 6px;
          padding: 1.1rem 1.3rem;
          margin-bottom: 0.9rem;
      }}
      .bbva-kpi {{
          background-color: #FFFFFF;
          border: 1px solid {BBVA_BORDER};
          border-top: 3px solid {BBVA_BLUE};
          border-radius: 6px;
          padding: 0.85rem 1.05rem;
          margin-bottom: 0.6rem;
      }}
      .bbva-kpi-label {{
          font-size: 0.75rem;
          font-weight: 600;
          color: #5A6B82 !important;
          text-transform: uppercase;
          letter-spacing: 0.04em;
      }}
      .bbva-kpi-val {{
          font-size: 1.48rem;
          font-weight: 700;
          color: {BBVA_NAVY} !important;
          margin-top: 0.18rem;
      }}
      .bbva-kpi-sub {{
          font-size: 0.78rem;
          color: {BBVA_BLUE} !important;
          margin-top: 0.12rem;
      }}

      /* Sekmeler (Tabs) */
      div[data-testid="stTabs"] button {{
          background-color: transparent !important;
          color: #4A5B73 !important;
          font-weight: 500 !important;
          font-size: 0.92rem !important;
          padding: 0.55rem 1.0rem !important;
      }}
      div[data-testid="stTabs"] button p {{
          color: #4A5B73 !important;
          font-weight: 500 !important;
      }}
      div[data-testid="stTabs"] button[aria-selected="true"] {{
          border-bottom: 3px solid {BBVA_BLUE} !important;
      }}
      div[data-testid="stTabs"] button[aria-selected="true"] p {{
          color: {BBVA_NAVY} !important;
          font-weight: 700 !important;
      }}

      /* Giriş kutuları, Selectbox, Multiselect ve NumberInput (Tam okunur koyu yazı + beyaz zemin) */
      [data-baseweb="select"] > div,
      [data-baseweb="input"] > div,
      [data-baseweb="base-input"],
      [data-testid="stNumberInputContainer"],
      input[type="number"], input[type="text"] {{
          background-color: #FFFFFF !important;
          color: {BBVA_NAVY} !important;
          border-color: #C5D1E0 !important;
      }}
      [data-testid="stNumberInputStepDown"],
      [data-testid="stNumberInputStepUp"] {{
          background-color: #F4F6F9 !important;
          color: {BBVA_NAVY} !important;
      }}
      [data-testid="stNumberInputStepDown"] svg,
      [data-testid="stNumberInputStepUp"] svg {{
          fill: {BBVA_NAVY} !important;
      }}
      [data-baseweb="select"] span,
      [data-baseweb="select"] div,
      [data-baseweb="select"] input {{
          color: {BBVA_NAVY} !important;
          -webkit-text-fill-color: {BBVA_NAVY} !important;
      }}
      [data-baseweb="select"] svg {{
          fill: {BBVA_NAVY} !important;
      }}

      /* Multiselect seçili etiketleri: yüksek özgüllükle BBVA Mavi zemin, Beyaz yazı ve ikon */
      [data-baseweb="select"] [data-baseweb="tag"],
      [data-baseweb="tag"] {{
          background-color: {BBVA_BLUE} !important;
      }}
      [data-baseweb="select"] [data-baseweb="tag"] span,
      [data-baseweb="tag"] span {{
          color: #FFFFFF !important;
          -webkit-text-fill-color: #FFFFFF !important;
      }}
      [data-baseweb="select"] [data-baseweb="tag"] svg,
      [data-baseweb="tag"] svg {{
          fill: #FFFFFF !important;
          color: #FFFFFF !important;
      }}

      /* Açılır liste (Popover / VirtualDropdown / Listbox) — tüm iç metinler koyu lacivert */
      [data-baseweb="popover"],
      [data-baseweb="menu"],
      ul[data-testid="stSelectboxVirtualDropdown"],
      ul[role="listbox"] {{
          background-color: #FFFFFF !important;
          border: 1px solid #C5D1E0 !important;
      }}
      ul[data-testid="stSelectboxVirtualDropdown"] li,
      li[role="option"] {{
          background-color: #FFFFFF !important;
          color: {BBVA_NAVY} !important;
      }}
      ul[data-testid="stSelectboxVirtualDropdown"] li *,
      li[role="option"] *,
      [data-baseweb="menu"] li * {{
          color: {BBVA_NAVY} !important;
      }}
      ul[data-testid="stSelectboxVirtualDropdown"] li:hover,
      ul[data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"],
      li[role="option"]:hover,
      li[role="option"][aria-selected="true"] {{
          background-color: #EBF3FA !important;
      }}

      /* Expander, Slider ve Uyarı kutuları */
      [data-testid="stExpander"] {{
          background-color: #FFFFFF !important;
          border: 1px solid {BBVA_BORDER} !important;
          border-radius: 6px !important;
      }}
      [data-testid="stExpander"] summary,
      [data-testid="stExpander"] summary * {{
          color: {BBVA_NAVY} !important;
      }}
      [data-testid="stSliderTickBarMin"],
      [data-testid="stSliderTickBarMax"],
      [data-testid="stThumbValue"] {{
          color: {BBVA_NAVY} !important;
      }}

      /* İkincil Butonlar: Beyaz zemin, BBVA Lacivert yazı */
      button[data-testid="stBaseButton-secondary"],
      .stButton > button[kind="secondary"] {{
          background-color: #FFFFFF !important;
          color: {BBVA_NAVY} !important;
          border: 1px solid {BBVA_BLUE} !important;
          font-weight: 600 !important;
      }}
      button[data-testid="stBaseButton-secondary"] p,
      button[data-testid="stBaseButton-secondary"] span,
      .stButton > button[kind="secondary"] p,
      .stButton > button[kind="secondary"] span {{
          color: {BBVA_NAVY} !important;
      }}
      button[data-testid="stBaseButton-secondary"]:hover {{
          background-color: #EBF3FA !important;
          border-color: {BBVA_NAVY} !important;
      }}

      /* Birincil (Primary) & İndirme (Download) Butonları: BBVA Lacivert zemin, Beyaz yazı */
      button[data-testid="stBaseButton-primary"],
      .stButton > button[kind="primary"],
      [data-testid="stDownloadButton"] > button {{
          background-color: {BBVA_NAVY} !important;
          color: #FFFFFF !important;
          border: 1px solid {BBVA_NAVY} !important;
          font-weight: 600 !important;
      }}
      button[data-testid="stBaseButton-primary"] p,
      button[data-testid="stBaseButton-primary"] span,
      .stButton > button[kind="primary"] p,
      .stButton > button[kind="primary"] span,
      [data-testid="stDownloadButton"] > button p,
      [data-testid="stDownloadButton"] > button span {{
          color: #FFFFFF !important;
      }}
      button[data-testid="stBaseButton-primary"]:hover,
      .stButton > button[kind="primary"]:hover,
      [data-testid="stDownloadButton"] > button:hover {{
          background-color: {BBVA_BLUE} !important;
          border-color: {BBVA_BLUE} !important;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


def bbva_fig(fig: go.Figure, title: str = "", height: int = 390, ytitle: str = "%") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=BBVA_NAVY, family="sans-serif"), x=0.01),
        height=height,
        margin=dict(l=50, r=24, t=48, b=44),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="sans-serif", size=11.5, color=BBVA_NAVY),
        yaxis=dict(title=ytitle, gridcolor="#EDF2F7", zerolinecolor="#CBD5E0", tickfont=dict(color=BBVA_NAVY)),
        xaxis=dict(gridcolor="#F7FAFC", showline=True, linecolor="#CBD5E0", tickfont=dict(color=BBVA_NAVY)),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0,
            bgcolor="rgba(255,255,255,0.85)", font=dict(color=BBVA_NAVY, size=11),
        ),
        hovermode="x unified",
    )
    return fig


def render_kpi(col, label: str, val: str, sub: str) -> None:
    col.markdown(
        f"""
        <div class="bbva-kpi">
          <div class="bbva-kpi-label">{label}</div>
          <div class="bbva-kpi-val">{val}</div>
          <div class="bbva-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_bundle() -> dict:
    return engine.load_static_bundle()


def get_default_conditions_pct(
    last_fit_date: str = "2026Q4",
    target: str = "CORED",
    full_hist_sub: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    qs = engine.build_forecast_quarters(last_fit_date, end_year=2031)
    yrs = sorted(list({int(q[:4]) for q in qs}))
    endo_names = engine.get_endo_names(target)
    cond_cols = engine.get_cond_edit_cols(target)

    ann_init = pd.DataFrame({"Yil": yrs})
    for c in cond_cols:
        ann_init[c] = np.nan
    if 2027 in yrs:
        ann_init.loc[ann_init["Yil"] == 2027, ["BASKET", "WAGE", "ENERGCPI", "FOOD", "SERV"]] = [24.0, 32.0, 23.0, 28.0, 32.0]
    if 2028 in yrs:
        ann_init.loc[ann_init["Yil"] == 2028, ["BASKET", "WAGE"]] = [27.0, 32.5]
    if 2029 in yrs:
        ann_init.loc[ann_init["Yil"] == 2029, ["SERV", "FOOD", "ENERGCPI"]] = [24.0, 21.0, 23.0]

    q_init = pd.DataFrame({"Donem": qs})
    for c in cond_cols:
        q_init[c] = np.nan

    cond_path = engine.DATA_DIR / "conditional_2026_2031.xlsx"
    if cond_path.exists():
        raw_c = pd.read_excel(cond_path, sheet_name="yuzde_gorunum")
        raw_c["Donem"] = raw_c["Donem"].astype(str).str.upper()
        raw_c = raw_c.set_index("Donem")
        for c in endo_names:
            if c in raw_c.columns:
                q_init[c] = [raw_c.loc[q, c] if q in raw_c.index else np.nan for q in qs]

    if full_hist_sub is not None and not full_hist_sub.empty:
        h_idx = full_hist_sub.copy()
        h_idx["Donem"] = h_idx["date"].astype(str).str.upper()
        h_idx = h_idx.set_index("Donem")
        for i, q in enumerate(qs):
            if q in h_idx.index:
                row_h = h_idx.loc[q]
                for c in endo_names:
                    if c in h_idx.columns and pd.notna(row_h[c]):
                        q_init.loc[i, c] = round(100.0 * float(row_h[c]), 2)
                if "d_PENSION_BILL_RAW" in h_idx.columns and pd.notna(row_h["d_PENSION_BILL_RAW"]):
                    q_init.loc[i, "PENSION"] = round(100.0 * float(row_h["d_PENSION_BILL_RAW"]), 2)
                if "FDEM" in h_idx.columns and pd.notna(row_h["FDEM"]):
                    q_init.loc[i, "FDEM"] = round(100.0 * float(row_h["FDEM"]), 2)
    return ann_init, q_init


def _get_app_password() -> str:
    try:
        if "APP_PASSWORD" in st.secrets:
            return str(st.secrets["APP_PASSWORD"])
    except Exception:
        pass
    return os.environ.get("APP_PASSWORD", "BBVA2026")


def _auth_token(pwd: str) -> str:
    """Şifreyi URL'de açığa çıkarmadan oturum kalıcılığı sağlayan imzalı HMAC belirteci."""
    return hmac.new(pwd.encode("utf-8"), b"bbva_enflasyon_auth_v1", hashlib.sha256).hexdigest()[:24]


def require_password() -> bool:
    """BBVA Research kurumsal şifre giriş ekranı (sayfa yenilemede oturumu korur)."""
    expected = _get_app_password()
    expected_tok = _auth_token(expected)

    if st.session_state.get("auth_ok", False):
        return True

    # Sayfa yenilendiğinde URL'deki imzalı oturum belirteciyle otomatik giriş
    q_tok = st.query_params.get("auth", "")
    if isinstance(q_tok, list):
        q_tok = q_tok[0] if q_tok else ""
    if q_tok and hmac.compare_digest(str(q_tok), expected_tok):
        st.session_state["auth_ok"] = True
        return True

    st.markdown(
        """
        <div class="bbva-header">
          <h1>Türkiye Enflasyon &amp; Makro Senaryo Analiz Platformu</h1>
          <p>Yetkili Erişim &nbsp;|&nbsp; BVARX-SVO (CORED v1 &amp; CPI v2) &amp; Ortho3 TVP-Phillips</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1.1, 1.3, 1.1])
    with mid:
        st.markdown('<div class="bbva-card">', unsafe_allow_html=True)
        st.markdown("#### Platform Girişi")
        st.caption("Model sonuçlarına ve interaktif senaryo simülatörüne erişmek için paylaşım şifresini girin.")
        with st.form("login_form", clear_on_submit=False):
            pwd_in = st.text_input("Erişim Şifresi:", type="password", key="pwd_input")
            remember = st.checkbox("Sayfa yenilendiğinde oturumu açık tut", value=True, key="pwd_rem")
            submitted = st.form_submit_button("Giriş Yap", type="primary", use_container_width=True)
        if submitted:
            if hmac.compare_digest(pwd_in.strip(), expected):
                st.session_state["auth_ok"] = True
                if remember:
                    st.query_params["auth"] = expected_tok
                st.rerun()
            else:
                st.error("Hatalı şifre. Lütfen tekrar deneyin.")
        st.markdown("</div>", unsafe_allow_html=True)
    return False


def main() -> None:
    if not require_password():
        return
    components.html(
        """
        <script>
        try {
          const ls = window.parent.localStorage;
          let cleared = false;
          for (let i = ls.length - 1; i >= 0; i--) {
            const k = ls.key(i);
            if (k && k.startsWith("stActiveTheme")) {
              const v = ls.getItem(k) || "";
              if (v.includes('"Dark"') || v.includes('"Auto"') || v.includes('Use system')) {
                ls.removeItem(k);
                cleared = true;
              }
            }
          }
          if (cleared) { window.parent.location.reload(); }
        } catch (e) {}
        </script>
        """,
        height=0,
    )
    bundle = get_bundle()
    default_end = str(bundle["hist_sub"]["date"].iloc[-1]).upper()
    default_start = str(bundle["hist_sub"]["date"].iloc[0]).upper()
    default_labels = {
        "CORED": f"{default_start} – {default_end} (CORED v1 Nihai Üretim, T={len(bundle['hist_sub'])})",
        "CPI": f"{default_start} – {default_end} (CPI v2 Nihai Üretim, T={len(bundle['hist_sub'])})",
    }

    if "model_states" not in st.session_state:
        st.session_state["model_states"] = {
            "CORED": {
                "bvar_post": bundle["bvar_post"],
                "tvp_post": bundle["tvp_post"],
                "hist_sub": bundle["hist_sub"],
                "bvar_shd": bundle["bvar_struct_hd"],
                "tvp_hd": bundle["tvp_hd"],
                "fit_label": default_labels["CORED"],
            },
            "CPI": {
                "bvar_post": bundle["cpi_post"],
                "tvp_post": None,
                "hist_sub": bundle["hist_sub"],
                "bvar_shd": bundle["cpi_struct_hd"],
                "tvp_hd": None,
                "fit_label": default_labels["CPI"],
            },
        }
    if "sim_results" not in st.session_state:
        st.session_state["sim_results"] = {}
    if "saved_scenarios" not in st.session_state:
        st.session_state["saved_scenarios"] = {"CORED": {}, "CPI": {}}

    # Kurumsal BBVA Başlık Şeridi + Üst Model Seçici (CORED v1 vs CPI v2)
    st.markdown(
        """
        <div class="bbva-header">
          <h1>Türkiye Enflasyon &amp; Makro Senaryo Analiz Platformu</h1>
          <p>Model #1A: Çekirdek Enflasyon BVARX-SVO (CORED — v1) &nbsp;|&nbsp; Model #1B: Manşet Enflasyon BVARX-SVO (CPI — v2) &nbsp;|&nbsp; Model #2: Ortho3 TVP-Phillips Eğrisi</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_opts = ["Model #1A: Çekirdek Enflasyon (CORED — Versiyon 1)"]
    if bundle.get("cpi_post") is not None:
        model_opts.append("Model #1B: Manşet Enflasyon (CPI — Versiyon 2)")

    sel_col1, sel_col2 = st.columns([2.2, 1.3])
    model_choice = sel_col1.radio("Aktif BVARX-SVO Model Versiyonu:", model_opts, horizontal=True, key="active_model_choice")
    tgt = "CPI" if "CPI" in model_choice else "CORED"
    tgt_tr = "Manşet Enflasyon (CPI)" if tgt == "CPI" else "Çekirdek Enflasyon (CORED)"
    endo_names = engine.get_endo_names(tgt)
    cond_cols = engine.get_cond_edit_cols(tgt)

    cur_st = st.session_state["model_states"][tgt]
    active_end_q = str(cur_st["hist_sub"]["date"].iloc[-1]).upper()
    hist_fdem_mean_pct = 100.0 * float(cur_st["hist_sub"]["FDEM"].mean())
    sel_col2.markdown(
        f"<div style='text-align:right; padding-top:1.45rem; font-size:0.84rem; color:{BBVA_BLUE};'>"
        f"Aktif Örneklem: <b>{cur_st['fit_label']}</b></div>",
        unsafe_allow_html=True,
    )

    # İlk açılışta (veya yeni ayrıştırma alanları eklenmişse) aktif hedef için baz simülasyonu hazır yükle
    if tgt not in st.session_state["sim_results"] or "pure_decomp_qoq" not in st.session_state["sim_results"][tgt]:
        ann0, q0 = get_default_conditions_pct(active_end_q, target=tgt, full_hist_sub=bundle["hist_sub"])
        rec0 = engine.reconcile_annual_and_quarterly(q0, ann0, cond_cols)
        base_res = engine.run_joint_simulation(
            cur_st["bvar_post"], cur_st["tvp_post"], cur_st["hist_sub"],
            rec0, index_pension=True, run_tvp=(tgt == "CORED"), target=tgt,
        )
        st.session_state["sim_results"][tgt] = base_res
        st.session_state["saved_scenarios"][tgt]["Baz Senaryo"] = base_res

    live_an = engine.compute_live_pt_and_fevd(cur_st["bvar_post"], H=12, max_draws=1000, target=tgt)

    tabs = st.tabs([
        "1. Modeller & Doğrulama",
        "2. Geçişkenlikler & FEVD",
        "3. Etki-Tepki (IRF)",
        "4. Tarihsel Ayrıştırma",
        "5. Koşullu Tahmin Kurulumu",
        "6. Simülasyon Sonuçları & Excel",
    ])

    # =========================================================================
    # SEKME 1: MODELLER, DEĞİŞKENLER & DOĞRULAMA (BACKTEST + TVP KATSAYI YOLLARI)
    # =========================================================================
    with tabs[0]:
        if tgt == "CORED":
            ev = bundle["eval_25_26"]
            rmse_b8 = float(np.sqrt(np.mean(ev["BVAR_Hata_yp"] ** 2)))
            rmse_t8 = float(np.sqrt(np.mean(ev["TVP_Hata_yp"] ** 2)))
            rmse_b26 = float(np.sqrt(np.mean(ev["BVAR_Hata_yp"].iloc[4:] ** 2)))
            tvp_in = bundle["tvp_json"]["in_sample"]
            bvar_full = bundle["bvar_json"]["full_sample"]

            k1, k2, k3, k4 = st.columns(4)
            render_kpi(k1, "CORED (v1) Durağanlık", f"%{100*bvar_full['stable_rate']:.1f}", f"p=2, λ₁=0.3162 ({bvar_full['n_used']} çekim)")
            render_kpi(k2, "Ortho3 TVP-Phillips R²", f"{tvp_in['in_r2']:.4f}", f"Örneklem-İçi RMSE: {tvp_in['in_rmse_yp']:.2f} yp")
            render_kpi(k3, "2025–2026 (8Ç) CORED OOS", f"{rmse_b8:.2f} yp", f"2026 (4Ç) RMSE: {rmse_b26:.2f} yp")
            render_kpi(k4, "2025–2026 (8Ç) TVP OOS", f"{rmse_t8:.2f} yp", "Sıfır veri sızıntılı (<=2024Q4 Fit)")
        else:
            cpi_j = bundle["cpi_json"]
            cpi_full = cpi_j["full_sample"]
            cpi_oos = cpi_j["oos_2025_2026"]
            cpi_r2 = float(live_an["villani_df"].loc[live_an["villani_df"]["Kod"] == "CPI", "R2 Denge (2021Q4+, %)"].iloc[0])

            k1, k2, k3, k4 = st.columns(4)
            render_kpi(k1, "CPI (v2) Durağanlık", f"%{100*cpi_full['stable_rate']:.1f}", f"p=2, λ₁=0.3162 ({cpi_full['n_used']} çekim)")
            render_kpi(k2, "Villani R2 CPI Dengesi", f"%{cpi_r2:.2f}/Ç", "Hedef: %4.00 – %4.50 (2021Q4+)")
            render_kpi(k3, "2025–2026 (8Ç) Koşullu RMSE", f"{cpi_oos['rmse_8q']:.2f} yp", f"2025: {cpi_oos['rmse_25']:.2f} | 2026: {cpi_oos['rmse_26']:.2f} yp")
            render_kpi(k4, "2025–2026 (8Ç) Koşulsuz RMSE", f"{cpi_oos['rmse_u8']:.2f} yp", "Sıfır veri sızıntılı (<=2024Q4 Fit)")

        sub1, sub2, sub3, sub4 = st.tabs([
            "Metodoloji & Değişken Dengeleri",
            f"2025–2026 Out-of-Sample Performans ({tgt})",
            "TVP-Phillips Zamanla Değişen Katsayılar & Aşama 1",
            "Emekli (PENSION) Verisi & OGAP İlişkisi",
        ])

        with sub1:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(
                    """
                    <div class="bbva-card">
                      <h4 style="margin-top:0;">Model #1A: CORED BVARX-SVO (v1)</h4>
                      <p style="font-size:0.86rem; line-height:1.5;">
                        <b>Hedef:</b> Çekirdek Enflasyon (<code>CORED</code>, 11 Endojen).<br>
                        <b>A₀ Önseli:</b> <code>BASICGOOD %32</code>, <code>SERV %32.5</code>, <code>FOOD %12</code>, <code>ENERGCPI %10</code>.<br>
                        <b>Emekli &amp; OGAP:</b> <code>d_PENSION(t-1)→OGAP</code> + <code>DUM2023Q1</code>; <code>PENSION 8Ç ≈ %11.6</code>, <code>OGAP 8Ç ≈ %29.7</code>, <code>WAGE R2 %5.0</code>.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    """
                    <div class="bbva-card" style="border-top: 3px solid #2DCCCD;">
                      <h4 style="margin-top:0;">Model #1B: Manşet CPI BVARX-SVO (v2)</h4>
                      <p style="font-size:0.86rem; line-height:1.5;">
                        <b>Hedef:</b> Mevsim Arınmış Manşet TÜFE (<code>CPI</code>, EVDS3 <code>OKTG01</code>, 11 Endojen).<br>
                        <b>h=0 Sepet Önseli:</b> <code>SERV %30–38</code>, <code>BASICGOOD %27–30</code>, <code>FOOD ~%25</code>, <code>ENERGCPI %10–15</code>, <code>ADMPRIC %10–13</code>.<br>
                        <b>Denge &amp; Performans:</b> <code>CPI R2 %4.0–4.5</code>, 2025–2026 8Ç Koşullu RMSE <code>0.32 yp</code>.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    """
                    <div class="bbva-card">
                      <h4 style="margin-top:0;">Model #2: Ortho3 TVP-Phillips</h4>
                      <p style="font-size:0.86rem; line-height:1.5;">
                        <b>Aşama 1 (FWL):</b> <code>ENERGCPI</code>, <code>FOOD</code>, <code>SERV</code> saf arz/tarife şoklarına (<code>u_E, u_F, u_S</code>) ayrıştırılır.<br>
                        <b>Aşama 2 (Seçici TVP-SV):</b> <code>CORED</code> için <code>CONST, CORED_L1, OGAP_L1, BASKET, WAGE, PENSION</code> zamanla değişir (Carter–Kohn FFBS).
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown(f"#### {tgt_tr}: Endojen Değişkenler, Cholesky Sıralaması ve Villani Uzun Dönem Dengeleri")
            st.dataframe(live_an["villani_df"], use_container_width=True, hide_index=True)

        with sub2:
            if tgt == "CORED":
                ev = bundle["eval_25_26"]
                rmse_b8 = float(np.sqrt(np.mean(ev["BVAR_Hata_yp"] ** 2)))
                rmse_t8 = float(np.sqrt(np.mean(ev["TVP_Hata_yp"] ** 2)))
                col_g1, col_g2 = st.columns([1.25, 1.0])
                with col_g1:
                    fig_ev = go.Figure()
                    fig_ev.add_trace(go.Scatter(
                        x=list(ev["Donem"]) + list(ev["Donem"])[::-1],
                        y=list(ev["TVP_P84_pct"]) + list(ev["TVP_P16_pct"])[::-1],
                        fill="toself", fillcolor="rgba(91,190,255,0.22)", line=dict(width=0), name="Ortho3 TVP %68 Bant",
                    ))
                    fig_ev.add_trace(go.Scatter(
                        x=ev["Donem"], y=ev["BVAR_Med_pct"], mode="lines+markers",
                        line=dict(color=BBVA_ORANGE, width=2.4, dash="dash"), name=f"BVARX-SVO (RMSE {rmse_b8:.2f})",
                    ))
                    fig_ev.add_trace(go.Scatter(
                        x=ev["Donem"], y=ev["TVP_Med_pct"], mode="lines+markers",
                        line=dict(color=BBVA_BLUE, width=2.5), name=f"Ortho3 TVP-Phillips (RMSE {rmse_t8:.2f})",
                    ))
                    fig_ev.add_trace(go.Scatter(
                        x=ev["Donem"], y=ev["Gercek_CORED_pct"], mode="lines+markers",
                        line=dict(color=BBVA_NAVY, width=3.0), name="Gerçekleşen CORED",
                    ))
                    bbva_fig(fig_ev, "2025Q1–2026Q4 CORED Out-of-Sample Tahmin Karşılaştırması (<=2024Q4 Fit)", height=390)
                    st.plotly_chart(fig_ev, use_container_width=True)

                with col_g2:
                    fig_err = go.Figure()
                    fig_err.add_trace(go.Bar(x=ev["Donem"], y=ev["BVAR_Hata_yp"], name="BVARX-SVO Hatası (yp)", marker_color=BBVA_ORANGE))
                    fig_err.add_trace(go.Bar(x=ev["Donem"], y=ev["TVP_Hata_yp"], name="Ortho3 TVP Hatası (yp)", marker_color=BBVA_BLUE))
                    bbva_fig(fig_err, "Çeyreklik CORED Tahmin Hataları (Gerçek - Tahmin, yp)", height=390, ytitle="yp")
                    fig_err.update_layout(barmode="group")
                    st.plotly_chart(fig_err, use_container_width=True)

                st.markdown("#### 2025–2026 (8 Çeyrek) CORED Sayısal Doğrulama Tablosu")
                st.dataframe(ev.round(2), use_container_width=True, hide_index=True)
            else:
                ev_c = bundle["cpi_oos_25_26"]
                r_c8 = float(np.sqrt(np.mean(ev_c["BVAR_CPI_Hata_yp"] ** 2)))
                r_u8 = float(np.sqrt(np.mean(ev_c["BVAR_CPI_Kosulsuz_Hata_yp"] ** 2)))
                col_g1, col_g2 = st.columns([1.25, 1.0])
                with col_g1:
                    fig_ev = go.Figure()
                    fig_ev.add_trace(go.Scatter(
                        x=list(ev_c["Donem"]) + list(ev_c["Donem"])[::-1],
                        y=list(ev_c["BVAR_CPI_P84_pct"]) + list(ev_c["BVAR_CPI_P16_pct"])[::-1],
                        fill="toself", fillcolor="rgba(45,204,205,0.22)", line=dict(width=0), name="Koşullu %68 Bant",
                    ))
                    fig_ev.add_trace(go.Scatter(
                        x=ev_c["Donem"], y=ev_c["BVAR_CPI_Kosulsuz_pct"], mode="lines+markers",
                        line=dict(color=BBVA_ORANGE, width=2.2, dash="dot"), name=f"Koşulsuz CPI (RMSE {r_u8:.2f})",
                    ))
                    fig_ev.add_trace(go.Scatter(
                        x=ev_c["Donem"], y=ev_c["BVAR_CPI_Med_pct"], mode="lines+markers",
                        line=dict(color=BBVA_BLUE, width=2.6, dash="dash"), name=f"Koşullu CPI (RMSE {r_c8:.2f})",
                    ))
                    fig_ev.add_trace(go.Scatter(
                        x=ev_c["Donem"], y=ev_c["Gercek_CPI_pct"], mode="lines+markers",
                        line=dict(color=BBVA_NAVY, width=3.0), name="Gerçekleşen Manşet CPI",
                    ))
                    bbva_fig(fig_ev, "2025Q1–2026Q4 Manşet CPI Out-of-Sample Performansı (<=2024Q4 Fit)", height=390)
                    st.plotly_chart(fig_ev, use_container_width=True)

                with col_g2:
                    fig_err = go.Figure()
                    fig_err.add_trace(go.Bar(x=ev_c["Donem"], y=ev_c["BVAR_CPI_Hata_yp"], name="Koşullu Hata (yp)", marker_color=BBVA_BLUE))
                    fig_err.add_trace(go.Bar(x=ev_c["Donem"], y=ev_c["BVAR_CPI_Kosulsuz_Hata_yp"], name="Koşulsuz Hata (yp)", marker_color=BBVA_ORANGE))
                    bbva_fig(fig_err, "Çeyreklik CPI Tahmin Hataları (Gerçek - Tahmin, yp)", height=390, ytitle="yp")
                    fig_err.update_layout(barmode="group")
                    st.plotly_chart(fig_err, use_container_width=True)

                st.markdown("#### 2025–2026 (8 Çeyrek) Manşet CPI Sayısal Doğrulama Tablosu")
                st.dataframe(ev_c.round(2), use_container_width=True, hide_index=True)

        with sub3:
            cp = bundle["tvp_coef_paths"]
            fig_cp = make_subplots(
                rows=2, cols=3,
                subplot_titles=(
                    "Kur Geçişkenliği (BASKET_t, %)", "Ücret Geçişkenliği (WAGE_t, %)", "Çıktı Açığı Eğimi (OGAP_{t-1}, %)",
                    "Emekli Ödemeleri (PENSION, %)", "Enflasyon Ataleti (CORED_{t-1}, %)", "Stokastik Oynaklık (σ_t, yp)",
                ),
                vertical_spacing=0.14, horizontal_spacing=0.06,
            )
            panels_cp = [
                ("BASKET", 100.0, BBVA_NAVY), ("WAGE", 100.0, BBVA_BLUE), ("OGAP_L1", 100.0, BBVA_GREEN),
                ("d_PENSION_BILL_RAW", 100.0, BBVA_ORANGE), ("CORED_L1", 100.0, BBVA_PURPLE), ("SV_Sigma_yp", 1.0, BBVA_RED),
            ]
            for idx, (col_b, mult, clr) in enumerate(panels_cp):
                r_i, c_i = idx // 3 + 1, idx % 3 + 1
                med = cp[f"{col_b}_Med"] * mult
                lo = cp[f"{col_b}_P16"] * mult
                hi = cp[f"{col_b}_P84"] * mult
                fig_cp.add_trace(go.Scatter(
                    x=list(cp["Donem"]) + list(cp["Donem"])[::-1], y=list(hi) + list(lo)[::-1],
                    fill="toself", fillcolor="rgba(91,190,255,0.20)", line=dict(width=0), showlegend=False,
                ), row=r_i, col=c_i)
                fig_cp.add_trace(go.Scatter(
                    x=cp["Donem"], y=med, mode="lines", line=dict(color=clr, width=2.3), showlegend=False,
                ), row=r_i, col=c_i)
            bbva_fig(fig_cp, f"Ortho3 TVP-Phillips: Zamanla Değişen Katsayı Yolları ve Stokastik Oynaklık ({cp['Donem'].iloc[0]}–{cp['Donem'].iloc[-1]})", height=560, ytitle="")
            st.plotly_chart(fig_cp, use_container_width=True)

            s1_models = bundle["stage1_json"]["models"]
            regs = bundle["stage1_json"]["regressors_order"]
            s1_tbl = pd.DataFrame({"Açıklayıcı Değişken": regs})
            for s1_tgt in ["ENERGCPI", "FOOD", "SERV"]:
                s1_tbl[f"{s1_tgt} Katsayısı (R²={s1_models[s1_tgt]['r2']:.3f})"] = [s1_models[s1_tgt]["coefficients"][r] for r in regs]
            st.markdown("#### Kayıtlı Aşama 1 Ortogonalizasyon Modelleri (Pipeline Katsayı Tablosu)")
            st.dataframe(s1_tbl.round(4), use_container_width=True, hide_index=True)

        with sub4:
            pdf = bundle.get("pension_df")
            if pdf is not None:
                fig_p = make_subplots(
                    rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                    subplot_titles=(
                        "1) Çeyreklik Emekli Fatura Artışı (d_PENSION_BILL_RAW, %) — Q1 & Q3 Testere Dişi",
                        "2) Reel Emekli Ödemeleri Endeksi (2005Q2=100) ve Toplam SGK Emekli Sayısı (Milyon)",
                        "3) Çıktı Açığı (OGAP, %) ve En Büyük Emekli Zammı Çeyrekleri (d_PENS ≥ %11)",
                    ),
                    specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}]],
                )
                b_cols = [BBVA_NAVY if (d.endswith("Q1") or d.endswith("Q3")) else "#B8C9DC" for d in pdf["Donem"]]
                fig_p.add_trace(go.Bar(x=pdf["Donem"], y=pdf["d_PENS_pct"], name="d_PENSION_BILL_RAW (%)", marker_color=b_cols), row=1, col=1)
                fig_p.add_trace(go.Scatter(x=pdf["Donem"], y=pdf["Real_Idx"], name="Reel Emekli Endeksi (Sol)", line=dict(color=BBVA_BLUE, width=2.4)), row=2, col=1, secondary_y=False)
                fig_p.add_trace(go.Scatter(x=pdf["Donem"], y=pdf["Ret_M"], name="SGK Emekli Sayısı (Milyon, Sağ)", line=dict(color=BBVA_ORANGE, width=2.2)), row=2, col=1, secondary_y=True)
                fig_p.add_trace(go.Scatter(x=pdf["Donem"], y=pdf["OGAP_pct"], name="Çıktı Açığı / OGAP (%)", line=dict(color=BBVA_NAVY, width=2.2), fill="tozeroy", fillcolor="rgba(45,204,205,0.16)"), row=3, col=1)
                big_p = pdf[pdf["d_PENS_pct"] >= 11.0]
                fig_p.add_trace(go.Scatter(x=big_p["Donem"], y=big_p["OGAP_pct"], mode="markers", name="d_PENS ≥ %11 (10/10'unda ΔOGAP < 0)", marker=dict(color=BBVA_RED, size=9)), row=3, col=1)
                bbva_fig(fig_p, f"Emekli Ödemeleri (PENSION_BILL) Verisi ve OGAP İlişkisi ({pdf['Donem'].iloc[0]}–{pdf['Donem'].iloc[-1]})", height=740, ytitle="")
                st.plotly_chart(fig_p, use_container_width=True)
                st.markdown(
                    """
                    <div class="bbva-card">
                      <h4 style="margin-top:0;">Neden BVAR'da Emekli Ödemelerinin Çıktı Açığına (OGAP) Etki-Tepkisi Hafif Negatif Görünüyor?</h4>
                      <p style="font-size:0.9rem; line-height:1.55;">
                        <b>1) İstatistiksel olarak sıfırdan farksız:</b> BVAR'da doğrudan <code>d_PENSION → OGAP</code> katsayısı medyan <code>-0.036</code> (%68 bandı <code>[-0.087, +0.013]</code>, sıfırı kesiyor).<br>
                        <b>2) Geriye dönük enflasyon endekslemesi (ters zamanlama):</b> Türkiye'de emekli zamları geçmiş 6 aylık enflasyona bağlandığı için, en yüksek nominal emekli artışları (<code>2022Q1, 2022Q3, 2023Q3, 2024Q1, 2024Q3, 2025Q1, 2025Q3, 2026Q3</code>) tam da kur/enflasyon şoklarının ve parasal sıkılaştırmanın ekonomiyi soğuttuğu (<code>ΔOGAP &lt; 0</code>) çeyreklerde zirve yapıyor.<br>
                        <b>3) Eşzamanlı dışsal şok çakışması:</b> Tarihin en büyük emekli faturası sıçraması olan <code>2023Q1</code> (+%39.9, EYT+zam) Kahramanmaraş depremleriyle (<code>ΔOGAP = -2.03 yp</code>), <code>2016Q3</code> ise 15 Temmuz şokuyla (<code>ΔOGAP = -3.69 yp</code>) aynı çeyreğe denk geliyor — en büyük 10 emekli zammı çeyreğinin <b>10/10'unda ΔOGAP negatif</b>.<br>
                        <b>4) Eşanlı (t) giriş &amp; gecikmeli talep kanalı:</b> Veri bir çeyrek ileri kaydırıldığında korelasyon pozitife dönüyor (<code>Corr(d_PENS_t, OGAP_{t+1}) = +0.12</code>); ancak eşanlı enflasyon artışı (<code>SERV/CORED</code>) reel gelir erozyonu üzerinden kümülatif <code>OGAP</code> tepkisini hafif negatifte tutuyor.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # =========================================================================
    # SEKME 2: GEÇİŞKENLİKLER (PASS-THROUGH) & FEVD
    # =========================================================================
    with tabs[1]:
        pt_df = live_an["pt_summary_df"]
        pt_h_df = live_an["pt_horizons_df"]
        fevd_df = live_an["fevd_df"]
        tvp_pt = bundle["tvp_pt"]

        sub_p1, sub_p2 = st.tabs([f"Kümülatif Geçişkenlikler ({tgt})", f"Tahmin Hatası Varyans Ayrıştırması ({tgt} FEVD)"])

        with sub_p1:
            c_l, c_r = st.columns([1.15, 1.0])
            with c_l:
                pt_sorted = pt_df.sort_values("8 Çeyrek (%)", ascending=True)
                fig_pt = go.Figure()
                fig_pt.add_trace(go.Bar(
                    y=pt_sorted["Şok / Değişken"], x=pt_sorted["Etki (h=0, %)"], name=f"{tgt} (h=0)",
                    orientation="h", marker_color=BBVA_SKY,
                    text=pt_sorted["Etki (h=0, %)"].map(lambda v: f"{v:.1f}%"), textposition="outside",
                ))
                fig_pt.add_trace(go.Bar(
                    y=pt_sorted["Şok / Değişken"], x=pt_sorted["4 Çeyrek (%)"], name=f"{tgt} (4Ç)",
                    orientation="h", marker_color=BBVA_AQUA,
                    text=pt_sorted["4 Çeyrek (%)"].map(lambda v: f"{v:.1f}%"), textposition="outside",
                ))
                fig_pt.add_trace(go.Bar(
                    y=pt_sorted["Şok / Değişken"], x=pt_sorted["8 Çeyrek (%)"], name=f"{tgt} (8Ç)",
                    orientation="h", marker_color=BBVA_NAVY,
                    text=pt_sorted["8 Çeyrek (%)"].map(lambda v: f"{v:.1f}%"), textposition="outside",
                ))
                bbva_fig(fig_pt, f"BVARX-SVO ({tgt}): h=0, 4Ç ve 8Ç Geçişkenlikler (%)", height=480, ytitle="")
                fig_pt.update_layout(barmode="group", xaxis=dict(title="Kümülatif Geçişkenlik (%)", range=[0, 58]))
                st.plotly_chart(fig_pt, use_container_width=True)

            with c_r:
                if tgt == "CORED":
                    fig_pt2 = go.Figure()
                    tp_s = tvp_pt.iloc[::-1]
                    fig_pt2.add_trace(go.Bar(
                        y=tp_s["Degisken"], x=tp_s["BVAR_8C_pct"], name="CORED BVARX-SVO (8Ç)",
                        orientation="h", marker_color=BBVA_ORANGE,
                    ))
                    fig_pt2.add_trace(go.Bar(
                        y=tp_s["Degisken"], x=tp_s["Kisa_Donem_pct"], name="Ortho3 TVP-Phillips (2025Q4)",
                        orientation="h", marker_color=BBVA_BLUE,
                    ))
                    bbva_fig(fig_pt2, "Model Karşılaştırması: Ortho3 TVP-Phillips vs CORED BVAR (%)", height=480, ytitle="")
                    fig_pt2.update_layout(barmode="group", xaxis=dict(title="Toplam Geçişkenlik (%)", range=[0, 58]))
                    st.plotly_chart(fig_pt2, use_container_width=True)
                else:
                    # CORED (v1) vs CPI (v2) 8Ç Geçişkenlik Karşılaştırması
                    cored_an = engine.compute_live_pt_and_fevd(
                        st.session_state["model_states"]["CORED"]["bvar_post"], H=12, max_draws=600, target="CORED"
                    )
                    m_cmp = pd.merge(
                        cored_an["pt_summary_df"][["Şok / Değişken", "Etki (h=0, %)", "8 Çeyrek (%)"]].rename(
                            columns={"Etki (h=0, %)": "CORED_h0", "8 Çeyrek (%)": "CORED_8C"}
                        ),
                        pt_df[["Şok / Değişken", "Etki (h=0, %)", "8 Çeyrek (%)"]].rename(
                            columns={"Etki (h=0, %)": "CPI_h0", "8 Çeyrek (%)": "CPI_8C"}
                        ),
                        on="Şok / Değişken",
                    ).sort_values("CPI_8C", ascending=True)
                    fig_pt2 = go.Figure()
                    fig_pt2.add_trace(go.Bar(
                        y=m_cmp["Şok / Değişken"], x=m_cmp["CORED_8C"], name="Çekirdek CORED (v1, 8Ç)",
                        orientation="h", marker_color=BBVA_ORANGE,
                        text=m_cmp["CORED_8C"].map(lambda v: f"{v:.1f}%"), textposition="outside",
                    ))
                    fig_pt2.add_trace(go.Bar(
                        y=m_cmp["Şok / Değişken"], x=m_cmp["CPI_8C"], name="Manşet CPI (v2, 8Ç)",
                        orientation="h", marker_color=BBVA_BLUE,
                        text=m_cmp["CPI_8C"].map(lambda v: f"{v:.1f}%"), textposition="outside",
                    ))
                    bbva_fig(fig_pt2, "Versiyon Karşılaştırması: Manşet CPI (v2) vs Çekirdek CORED (v1) — 8Ç (%)", height=480, ytitle="")
                    fig_pt2.update_layout(barmode="group", xaxis=dict(title="8 Çeyrek Kümülatif Geçişkenlik (%)", range=[0, 58]))
                    st.plotly_chart(fig_pt2, use_container_width=True)

            shock_opts = [c for c in pt_h_df.columns if c != "Ufuk_Ceyrek"]
            default_sh = [s for s in ["BASKET", "WAGE", "SERV", "BASICGOOD", "FOOD", "ENERGCPI", "ADMPRIC", "OGAP", "PENSION_BILL"] if s in shock_opts]
            sel_sh = st.multiselect("Ufuk eğrisinde (h = 0..12) gösterilecek şoklar:", shock_opts, default=default_sh[:6], key=f"ms_pt_{tgt}")
            if sel_sh:
                pal = [BBVA_NAVY, BBVA_BLUE, BBVA_ORANGE, BBVA_AQUA, BBVA_GREEN, BBVA_PURPLE, BBVA_RED]
                fig_h = go.Figure()
                for idx, sh in enumerate(sel_sh):
                    fig_h.add_trace(go.Scatter(
                        x=pt_h_df["Ufuk_Ceyrek"], y=pt_h_df[sh], mode="lines+markers", name=sh,
                        line=dict(color=pal[idx % len(pal)], width=2.4),
                    ))
                bbva_fig(fig_h, f"{tgt} — Ufuk Bazlı Kümülatif Geçişkenlik Eğrileri (h = 0..12 Çeyrek)", height=360, ytitle="Geçişkenlik (%)")
                fig_h.update_xaxes(title="Ufuk (Çeyrek)")
                st.plotly_chart(fig_h, use_container_width=True)

            st.markdown(f"#### BVARX-SVO ({tgt}) Ufuk Bazlı Geçişkenlik ve Güven Aralığı Tablosu")
            st.dataframe(pt_df.round(2), use_container_width=True, hide_index=True)
            if tgt == "CORED":
                st.markdown("#### Ortho3 TVP-Phillips (2025Q4) Kısa/Uzun Dönem Geçişkenlik Tablosu")
                st.dataframe(tvp_pt.round(2), use_container_width=True, hide_index=True)

        with sub_p2:
            fig_fevd = go.Figure()
            fevd_colors = [BBVA_RED, "#5BBEFF", BBVA_NAVY, BBVA_GREEN, BBVA_BLUE, BBVA_ORANGE, "#E67E22", "#27AE60", "#2E86C1", BBVA_AQUA, BBVA_PURPLE]
            for idx, v in enumerate(endo_names):
                fig_fevd.add_trace(go.Bar(x=fevd_df["Ufuk_Ceyrek"], y=fevd_df[v], name=v, marker_color=fevd_colors[idx % len(fevd_colors)]))
            bbva_fig(fig_fevd, f"{tgt} Tahmin Hatası Varyans Ayrıştırması (FEVD, h = 0..12 Çeyrek, %)", height=430, ytitle="Pay (%)")
            fig_fevd.update_layout(barmode="stack", xaxis_title="Ufuk (Çeyrek)")
            st.plotly_chart(fig_fevd, use_container_width=True)
            st.markdown(f"#### {tgt} FEVD Sayısal Tablosu (%)")
            st.dataframe(fevd_df.round(2), use_container_width=True, hide_index=True)

    # =========================================================================
    # SEKME 3: BVAR ETKİ-TEPKİ (IRF) ANALİZİ
    # =========================================================================
    with tabs[2]:
        irf_c1, irf_c2, irf_c3 = st.columns([1.4, 1.2, 1.2])
        all_shocks_irf = ["PENSION_BILL"] + endo_names
        sel_shock = irf_c1.selectbox("Şok Kaynağı Seçin:", all_shocks_irf, index=0, key=f"irf_sh_{tgt}")
        sel_scale = irf_c2.radio("Şok Ölçeği:", ["Normalize (+10 yp; OGAP +1 yp)", "1 Standart Sapma (1-SD)"], horizontal=True, key=f"irf_sc_{tgt}")
        sel_cum = irf_c3.radio("Tepki Türü:", ["Kümülatif Tepki (yp)", "Çeyreklik Tepki (QoQ, yp)"], horizontal=True, key=f"irf_cm_{tgt}")

        mode_key = "norm" if "Normalize" in sel_scale else "1sd"
        irf_res = engine.compute_live_irf_for_shock(cur_st["bvar_post"], sel_shock, shock_mode=mode_key, H=12, max_draws=1000, target=tgt)
        pack = irf_res["cum"] if "Kümülatif" in sel_cum else irf_res["qoq"]

        fig_top3 = make_subplots(rows=1, cols=3, subplot_titles=(f"{tgt} Tepkisi (yp)", "Hizmet / SERV Tepkisi (yp)", "Çıktı Açığı / OGAP Tepkisi (yp)"))
        for c_i, (v_nm, clr) in enumerate([(tgt, BBVA_NAVY), ("SERV", BBVA_BLUE), ("OGAP", BBVA_GREEN)], start=1):
            d_v = pack[v_nm]
            hx = d_v["h"]
            fig_top3.add_trace(go.Scatter(
                x=list(hx) + list(hx)[::-1], y=list(d_v["p95"]) + list(d_v["p05"])[::-1],
                fill="toself", fillcolor="rgba(91,190,255,0.14)", line=dict(width=0), name="%90 Bant" if c_i == 1 else "", showlegend=(c_i == 1),
            ), row=1, col=c_i)
            fig_top3.add_trace(go.Scatter(
                x=list(hx) + list(hx)[::-1], y=list(d_v["p84"]) + list(d_v["p16"])[::-1],
                fill="toself", fillcolor="rgba(20,100,165,0.24)", line=dict(width=0), name="%68 Bant" if c_i == 1 else "", showlegend=(c_i == 1),
            ), row=1, col=c_i)
            fig_top3.add_trace(go.Scatter(
                x=hx, y=d_v["med"], mode="lines+markers", line=dict(color=clr, width=2.6), name=v_nm, showlegend=False,
            ), row=1, col=c_i)
        bbva_fig(fig_top3, f"{irf_res['shock_label']} — {tgt} Modeli Temel Hedef Tepkileri ({sel_cum})", height=370, ytitle="yp")
        st.plotly_chart(fig_top3, use_container_width=True)

        n_en = len(endo_names)
        fig_all10 = make_subplots(rows=3, cols=4, subplot_titles=endo_names, vertical_spacing=0.12, horizontal_spacing=0.04)
        for idx, v_nm in enumerate(endo_names):
            r_i, c_i = idx // 4 + 1, idx % 4 + 1
            d_v = pack[v_nm]
            hx = d_v["h"]
            fig_all10.add_trace(go.Scatter(
                x=list(hx) + list(hx)[::-1], y=list(d_v["p84"]) + list(d_v["p16"])[::-1],
                fill="toself", fillcolor="rgba(91,190,255,0.22)", line=dict(width=0), showlegend=False,
            ), row=r_i, col=c_i)
            fig_all10.add_trace(go.Scatter(
                x=hx, y=d_v["med"], mode="lines", line=dict(color=BBVA_NAVY, width=2.2), showlegend=False,
            ), row=r_i, col=c_i)
        bbva_fig(fig_all10, f"{irf_res['shock_label']} — Tüm {n_en} Endojen Değişkenin Tepkisi (%68 Bant, yp)", height=620, ytitle="")
        st.plotly_chart(fig_all10, use_container_width=True)

        irf_tbl = pd.DataFrame({"Ufuk (Çeyrek)": np.arange(13)})
        for v_nm in endo_names:
            irf_tbl[f"{v_nm} (Med, yp)"] = pack[v_nm]["med"].round(3)
        irf_tbl[f"{tgt} [%68 Alt]"] = pack[tgt]["p16"].round(3)
        irf_tbl[f"{tgt} [%68 Üst]"] = pack[tgt]["p84"].round(3)
        irf_tbl[f"{tgt} P(>0, %)"] = pack[tgt]["prob_pos"].round(1)
        st.markdown(f"#### Sayısal Etki-Tepki Tablosu — {irf_res['shock_label']} ({sel_cum})")
        st.dataframe(irf_tbl, use_container_width=True, hide_index=True)

    # =========================================================================
    # SEKME 4: TARİHSEL AYRIŞTIRMA (HISTORICAL DECOMPOSITION)
    # =========================================================================
    with tabs[3]:
        hd_c1, hd_c2 = st.columns([1.8, 1.2])
        hd_opts = [
            f"1) Makro Şok Bazlı (Villani FEVD Ayrıştırılmış — YoY & QoQ)",
            f"2) Saf Şok Ayrıştırması (Villani Denge Ayrı — ECB/BEAR Standardı)",
            f"3) Sepet Bazlı (Yapısal Cholesky Denklem Ayrıştırması)",
        ]
        if tgt == "CORED":
            hd_opts.append("4) Ortho3 TVP-Phillips — Kesin Tarihsel Ayrıştırma (Saf Alt-Bileşenli)")

        hd_mode = hd_c1.radio("Tarihsel Ayrıştırma Yöntemi:", hd_opts, horizontal=False, key=f"hd_m_{tgt}")
        focus_start = hd_c2.selectbox("Başlangıç Dönemi Filtresi:", ["2018Q1 (Yakın Dönem Odak)", "2014Q1", "2010Q1", "2006Q2 (Tam Örneklem)"], index=0, key=f"hd_st_{tgt}")
        st_q_filter = focus_start.split()[0]

        def _hd_to_yoy(df_q: pd.DataFrame) -> pd.DataFrame:
            comp_c = [c for c in df_q.columns if c not in ("Donem", "Gercek")]
            rates = df_q["Gercek"].to_numpy(float)
            rows = []
            for i in range(3, len(df_q)):
                yoy_t = 100.0 * (float(np.prod(1.0 + rates[i - 3 : i + 1] / 100.0)) - 1.0)
                lsum = float(np.sum(rates[i - 3 : i + 1]))
                kap = (yoy_t / lsum) if abs(lsum) > 1e-6 else 1.0
                r_y = {"Donem": df_q["Donem"].iloc[i], "Gercek": yoy_t}
                for c in comp_c:
                    r_y[c] = kap * float(np.sum(df_q[c].iloc[i - 3 : i + 1]))
                rows.append(r_y)
            return pd.DataFrame(rows)

        hd_palette_ext = dict(DECOMP_PALETTE)
        hd_palette_ext.update({
            "Villani Denge + Başlangıç": "#CBD5E1",
            "Hizmet (Saf)": BBVA_AQUA,
            "Gıda + Temel Mal (Saf)": "#27AE60",
            "Enerji + Yönetilen (Saf)": BBVA_ORANGE,
            "Dış Maliyet (OIL+IMP)": BBVA_PURPLE,
            f"{tgt} Ataleti / Öz": "#95A5A6",
            "Dış Talep (FDEM)": "#D5DBDB",
        })

        if "Makro Şok Bazlı" in hd_mode or "Saf Şok" in hd_mode:
            is_pure_hd = "Saf Şok" in hd_mode
            bhd = (bundle["cpi_shock_hd"] if tgt == "CPI" else bundle["bvar_shock_hd"]).copy()
            fevd8_row = live_an["fevd_df"].loc[live_an["fevd_df"]["Ufuk_Ceyrek"] == 8, endo_names].iloc[0].to_numpy(float)
            w_hd = fevd8_row.copy()
            w_hd[0] = 0.0
            w_hd[3] = 0.0
            w_hd = w_hd / max(float(np.sum(w_hd)), 1e-15)
            w_map = dict(zip(endo_names, w_hd))

            base_hd = bhd["Villani_Ortalama"] + bhd["Baslangic_Kosulu"]
            bg_col = bhd["Sok_BASICGOOD"] if "Sok_BASICGOOD" in bhd.columns else 0.0
            hd_dict = {"Donem": bhd["Çeyrek"], "Gercek": bhd[f"Gerçekleşen_{tgt}"]}
            if is_pure_hd:
                hd_dict["Villani Denge + Başlangıç"] = base_hd
                mul = 0.0
            else:
                mul = 1.0
            hd_dict["Kur (BASKET)"] = bhd["Sok_BASKET"] + mul * base_hd * w_map["BASKET"]
            hd_dict["Ücret (WAGE)"] = bhd["Sok_WAGE"] + mul * base_hd * w_map["WAGE"]
            hd_dict["Çıktı Açığı (OGAP)"] = bhd["Sok_OGAP"]
            hd_dict["Hizmet (Saf)"] = bhd["Sok_SERV"] + mul * base_hd * w_map["SERV"]
            hd_dict["Gıda + Temel Mal (Saf)"] = bhd["Sok_FOOD"] + bg_col + mul * base_hd * (w_map["FOOD"] + w_map.get("BASICGOOD", 0.0))
            hd_dict["Enerji + Yönetilen (Saf)"] = bhd["Sok_ENERGCPI"] + bhd["Sok_ADMPRIC"] + mul * base_hd * (w_map["ENERGCPI"] + w_map["ADMPRIC"])
            hd_dict["Dış Maliyet (OIL+IMP)"] = bhd["Sok_OIL"] + bhd["Sok_IMPORT"] + mul * base_hd * w_map["IMPORT"]
            hd_dict["Emekli (PENSION)"] = bhd["Exo_PENSION_BILL"]
            hd_dict[f"{tgt} Ataleti / Öz"] = bhd[f"Sok_{tgt}"] + mul * base_hd * w_map[tgt] + bhd["Exo_COVID"] + bhd["Exo_Mevsimsellik"]
            hd_dict["Dış Talep (FDEM)"] = bhd["Exo_FDEM"]
            hd_full_q = pd.DataFrame(hd_dict)
        elif "Sepet Bazlı" in hd_mode:
            shd = cur_st["bvar_shd"].copy()
            hd_full_q = pd.DataFrame({
                "Donem": shd["Çeyrek"],
                "Gercek": shd[f"Gerçekleşen_{tgt}"],
                "Kur (BASKET)": shd["Kur_BASKET"],
                "Ücret (WAGE)": shd["Ucret_WAGE"],
                "Hizmet (SERV)": shd["Hizmet_SERV"],
                "Temel Mal (BASICGOOD)": shd["TemelMal_BASICGOOD"] if "TemelMal_BASICGOOD" in shd.columns else 0.0,
                "Gıda (FOOD)": shd["Gida_FOOD"],
                "Enerji + Yönetilen": shd["Enerji_ENERGCPI"] + shd["Yonetilen_ADMPRIC"],
                "Çıktı Açığı (OGAP)": shd["Cikti_Acigi_OGAP"],
                "Emekli (PENSION)": shd["Emekli_PENSION"],
                f"{tgt} Ataleti": shd[f"{tgt}_Ataleti"],
                "Saf Sabit (c) + Diğer": (
                    shd["Saf_Sabit_c"] + shd["Dis_Maliyet_OIL_IMPORT"]
                    + shd["Exo_FDEM"] + shd["Exo_COVID"] + shd["Exo_Mevsimsellik"] + shd[f"Yapisal_Artik_u_{tgt}"]
                ),
            })
        else:
            thd = cur_st["tvp_hd"].copy()
            hd_full_q = pd.DataFrame({
                "Donem": thd["Donem"],
                "Gercek": thd["CORED_Gercek_pct"],
                "Kur (BASKET)": thd["Kur_BASKET"],
                "Ücret (WAGE)": thd["Ucret_WAGE"],
                "Yönetilen (ADMPRIC)": thd["Yonetilen_ADMPRIC"],
                "Çıktı Açığı (OGAP)": thd["Cikti_Acigi_OGAP"],
                "Dış Maliyet (OIL+IMP)": thd["Dis_Maliyet_OIL_IMPORT"],
                "Emekli (PENSION)": thd["Emekli_PENSION"],
                "Saf Alt-Bileşen (u_E+u_F+u_S)": thd["Saf_u_ENERGCPI"] + thd["Saf_u_FOOD"] + thd["Saf_u_SERV"],
                "Sabit + Atalet + Diğer": thd["Sabit_ve_Atalet"] + thd["Diger_Kontroller"] + thd["Model_Artigi"],
            })

        hd_yoy_full = _hd_to_yoy(hd_full_q)
        hd_plot_yoy = hd_yoy_full[hd_yoy_full["Donem"] >= st_q_filter].reset_index(drop=True)
        hd_plot_df = hd_full_q[hd_full_q["Donem"] >= st_q_filter].reset_index(drop=True)
        comp_cols = [c for c in hd_plot_df.columns if c not in ("Donem", "Gercek")]
        hd_end_lbl = str(hd_plot_df["Donem"].iloc[-1]) if not hd_plot_df.empty else active_end_q

        if not hd_plot_yoy.empty:
            fig_hdy = go.Figure()
            for c in comp_cols:
                fig_hdy.add_trace(go.Bar(x=hd_plot_yoy["Donem"], y=hd_plot_yoy[c], name=c, marker_color=hd_palette_ext.get(c, BBVA_BLUE)))
            fig_hdy.add_trace(go.Scatter(
                x=hd_plot_yoy["Donem"], y=hd_plot_yoy["Gercek"], mode="lines+markers",
                line=dict(color="#111111", width=2.8), name=f"Gerçekleşen {tgt} YoY (%)",
            ))
            bbva_fig(fig_hdy, f"{tgt_tr} — Çeyreksel Frekansta Yıllık (YoY %) Tarihsel Ayrıştırması ({st_q_filter} – {hd_end_lbl})", height=460, ytitle="Yıllık Katkı / Enflasyon (%)")
            fig_hdy.update_layout(barmode="relative")
            st.plotly_chart(fig_hdy, use_container_width=True)

        fig_hd = go.Figure()
        for c in comp_cols:
            fig_hd.add_trace(go.Bar(x=hd_plot_df["Donem"], y=hd_plot_df[c], name=c, marker_color=hd_palette_ext.get(c, BBVA_BLUE)))
        fig_hd.add_trace(go.Scatter(
            x=hd_plot_df["Donem"], y=hd_plot_df["Gercek"], mode="lines+markers",
            line=dict(color="#111111", width=2.8), name=f"Gerçekleşen {tgt} QoQ (%)",
        ))
        bbva_fig(fig_hd, f"{tgt_tr} — Çeyreklik (QoQ %) Tarihsel Ayrıştırması ({st_q_filter} – {hd_end_lbl})", height=450, ytitle="Çeyreklik Katkı / Enflasyon (%)")
        fig_hd.update_layout(barmode="relative")
        st.plotly_chart(fig_hd, use_container_width=True)

        hd_tb1, hd_tb2 = st.tabs([
            "Yıllık (YoY %) Tarihsel Ayrıştırma Tablosu",
            "Çeyreklik (QoQ %) Tarihsel Ayrıştırma Tablosu",
        ])
        with hd_tb1:
            st.dataframe(hd_plot_yoy.round(2), use_container_width=True, hide_index=True)
        with hd_tb2:
            st.dataframe(hd_plot_df.round(2), use_container_width=True, hide_index=True)

    # =========================================================================
    # SEKME 5: KOŞULLU / KOŞULSUZ TAHMİN & MODEL FİT KURULUMU
    # =========================================================================
    with tabs[4]:
        with st.expander(f"Model Tahmin (Fit) Dönemini Değiştir & {tgt} Modelini Yeniden Tahmin Et (Aktif: {cur_st['fit_label']})", expanded=False):
            all_dates = sorted(bundle["hist_sub"]["date"].astype(str).str.upper().tolist())
            st.caption("Veri seti 2005Q2 – 2026Q4 aralığının tamamını kapsar (2026Q4'te resmi açıklaması beklenen OGAP = -%0.15 ve WAGE = +%7.85 BVAR koşullu nowcast değerleriyle tamamlanmıştır).")
            fc1, fc2, fc3, fc4, fc5 = st.columns([1, 1, 1, 1.3, 1.1])
            start_fit = fc1.selectbox("Fit Başlangıç:", all_dates[:25], index=0, key=f"st_fit_{tgt}")
            end_opts = all_dates[-28:]
            end_fit = fc2.selectbox("Fit Bitiş:", end_opts, index=len(end_opts) - 1, key=f"en_fit_{tgt}")
            nsim_ui = fc3.slider("MCMC Çekim Sayısı:", 1500, 5000, 2500, step=500, key=f"nsim_{tgt}")
            if fc4.button(f"{tgt} Modelini Yeniden Fit Et", type="primary", use_container_width=True, key=f"btn_fit_{tgt}"):
                with st.spinner(f"BVARX-SVO ({tgt}) {start_fit}–{end_fit} üzerinde tahmin ediliyor..."):
                    refit_out = engine.refit_both_models(start_fit, end_fit, nsim=nsim_ui, target=tgt)
                    st.session_state["model_states"][tgt] = {
                        "bvar_post": refit_out["bvar_post"],
                        "tvp_post": refit_out["tvp_post"],
                        "hist_sub": refit_out["hist_sub"],
                        "bvar_shd": refit_out["bvar_struct_hd"],
                        "tvp_hd": refit_out["tvp_hd"],
                        "fit_label": refit_out["label"],
                    }
                    new_end = str(refit_out["hist_sub"]["date"].iloc[-1]).upper()
                    a_n, q_n = get_default_conditions_pct(new_end, target=tgt, full_hist_sub=bundle["hist_sub"])
                    r_n = engine.reconcile_annual_and_quarterly(q_n, a_n, cond_cols)
                    st.session_state["sim_results"][tgt] = engine.run_joint_simulation(
                        refit_out["bvar_post"], refit_out["tvp_post"], refit_out["hist_sub"],
                        r_n, index_pension=True, run_tvp=(tgt == "CORED"), target=tgt,
                    )
                st.success(f"{tgt} modeli {refit_out['label']} üzerinde güncellendi ve tahmin ufku {engine.build_forecast_quarters(new_end, 2031)[0]}–2031Q4 olarak hizalandı!")
                st.rerun()
            if fc5.button("Varsayılana Sıfırla", use_container_width=True, key=f"btn_rst_{tgt}"):
                st.session_state["model_states"][tgt] = {
                    "bvar_post": bundle["cpi_post"] if tgt == "CPI" else bundle["bvar_post"],
                    "tvp_post": None if tgt == "CPI" else bundle["tvp_post"],
                    "hist_sub": bundle["hist_sub"],
                    "bvar_shd": bundle["cpi_struct_hd"] if tgt == "CPI" else bundle["bvar_struct_hd"],
                    "tvp_hd": None if tgt == "CPI" else bundle["tvp_hd"],
                    "fit_label": default_labels[tgt],
                }
                a_0, q_0 = get_default_conditions_pct(default_end, target=tgt, full_hist_sub=bundle["hist_sub"])
                r_0 = engine.reconcile_annual_and_quarterly(q_0, a_0, cond_cols)
                st.session_state["sim_results"][tgt] = engine.run_joint_simulation(
                    st.session_state["model_states"][tgt]["bvar_post"],
                    st.session_state["model_states"][tgt]["tvp_post"],
                    bundle["hist_sub"],
                    r_0, index_pension=True, run_tvp=(tgt == "CORED"), target=tgt,
                )
                st.rerun()

        fc_qs_active = engine.build_forecast_quarters(active_end_q, end_year=2031)
        fc_start_q = fc_qs_active[0] if fc_qs_active else "2027Q1"

        st.markdown('<div class="bbva-card">', unsafe_allow_html=True)
        sc1, sc2, sc3, sc4 = st.columns([1.4, 1.5, 1.5, 1.4])
        sc1.markdown(
            f"<div style='font-size:0.84rem; color:#072146;'><b>FDEM Boş Bırakılırsa:</b><br>"
            f"Tarihsel Ortalama = <b>+%{hist_fdem_mean_pct:.2f}/çeyrek</b><br>"
            f"<span style='color:#5A6B82; font-size:0.77rem;'>({cur_st['hist_sub']['date'].iloc[0].upper()}–{active_end_q} ortalaması)</span></div>",
            unsafe_allow_html=True,
        )
        idx_pens = sc2.checkbox("PENSION boş bırakılırsa 6A enflasyona otomatik endeksle", value=True, key=f"chk_pens_{tgt}")
        if tgt == "CORED":
            run_tvp_opt = sc3.checkbox("Ortho3 TVP-Phillips sonuçlarını da üret", value=True, key="chk_tvp_cored")
        else:
            run_tvp_opt = False
            sc3.markdown("<div style='font-size:0.82rem; color:#5A6B82; padding-top:0.35rem;'>Manşet CPI (v2) modunda yalnızca 11 değişkenli BVARX-SVO çalıştırılır.</div>", unsafe_allow_html=True)
        preset_mode = sc4.selectbox("Koşul Şablonu:", [f"Baz Koşullu Senaryo ({fc_start_q}–2031Q4)", "Saf Koşulsuz (Unconditional)"], key=f"preset_{tgt}")
        st.markdown("</div>", unsafe_allow_html=True)

        ann_init, q_init = get_default_conditions_pct(active_end_q, target=tgt, full_hist_sub=bundle["hist_sub"])
        if "Koşulsuz" in preset_mode:
            for c in cond_cols:
                ann_init[c] = np.nan
                q_init[c] = np.nan

        ed_key_sfx = f"{tgt}_{active_end_q}_{'unc' if 'Koşulsuz' in preset_mode else 'base'}"
        ed_t1, ed_t2, ed_t3 = st.tabs([
            f"1. Yıllık Kümüle (%) Hedefler ({ann_init['Yil'].iloc[0]}–{ann_init['Yil'].iloc[-1]})",
            f"2. Çeyreklik (%) Varsayımlar ({fc_start_q}–2031Q4)",
            "3. Uyumlaştırılmış Nihai Çeyreklik Koşul Önizlemesi",
        ])
        with ed_t1:
            st.caption(f"11 endojen değişken (`{tgt}` dahil) + **PENSION** (Q1/Q3 ağırlıklı %50-%50 dağılır) ve **FDEM** (eşit dağılır) için yıllık kümüle (%) hedef girebilirsiniz. Boş bırakılan **PENSION** çeyrekleri 6A {tgt} enflasyonuna otomatik endekslenir; boş bırakılan **FDEM** çeyrekleri tarihsel ortalama (+%{hist_fdem_mean_pct:.2f}) alır.")
            df_ann_edit = st.data_editor(ann_init, use_container_width=True, hide_index=True, key=f"ann_ed_{ed_key_sfx}")
        with ed_t2:
            st.caption("İstediğiniz çeyreklerde hem endojen değişkenlere hem de **PENSION** ve **FDEM** sütunlarına doğrudan çeyreklik (%) değer girebilirsiniz. Aynı yıl için hem çeyreklik hem yıllık hedef verilirse kalan boş çeyrekler otomatik uyumlu çözülür.")
            df_q_edit = st.data_editor(q_init, use_container_width=True, hide_index=True, height=350, key=f"q_ed_{ed_key_sfx}")

        reconciled_preview = engine.reconcile_annual_and_quarterly(df_q_edit, df_ann_edit, cond_cols)
        with ed_t3:
            st.caption(f"Modele beslenecek uyumlaştırılmış çeyreklik koşul matrisi (`NaN` hücreler: endojenler serbest tahmin edilir, `PENSION` otomatik 6A {tgt} enflasyonuna endekslenir, `FDEM` tarihsel ortalama +%{hist_fdem_mean_pct:.2f} alır):")
            st.dataframe(reconciled_preview.round(2), use_container_width=True, hide_index=True)

        saved_dict = st.session_state["saved_scenarios"][tgt]
        run_c1, run_c2 = st.columns([1.4, 2.2])
        default_sc_name = f"Senaryo {len(saved_dict) + 1}"
        scen_name_in = run_c1.text_input(
            "Senaryo Adı (Karşılaştırmaya Kaydet):",
            value=default_sc_name,
            key=f"sc_name_{tgt}",
        )
        with run_c2:
            st.write("")
            run_clicked = st.button(
                f"{tgt} Simülasyonunu Çalıştır & Karşılaştırmaya Kaydet",
                type="primary",
                use_container_width=True,
                key=f"btn_sim_{tgt}",
            )
        if run_clicked:
            clean_nm = scen_name_in.strip() or default_sc_name
            with st.spinner(f"Koşullar uyumlaştırılıyor ve '{clean_nm}' ({tgt}) simülasyonu çalıştırılıyor..."):
                new_res = engine.run_joint_simulation(
                    cur_st["bvar_post"],
                    cur_st["tvp_post"],
                    cur_st["hist_sub"],
                    reconciled_preview,
                    index_pension=idx_pens,
                    run_tvp=run_tvp_opt,
                    target=tgt,
                )
                st.session_state["sim_results"][tgt] = new_res
                st.session_state["saved_scenarios"][tgt][clean_nm] = new_res
            st.success(f"**'{clean_nm}'** başarıyla hesaplandı ve kaydedildi! **6. Sekme → D) Senaryo Karşılaştırması** alt sekmesinde tüm senaryoları yan yana kıyaslayabilirsiniz.")
        if saved_dict:
            st.caption(f"Kayıtlı {tgt} Senaryoları ({len(saved_dict)}): " + " · ".join(f"**{k}**" for k in saved_dict.keys()))

    # =========================================================================
    # SEKME 6: SİMÜLASYON SONUÇLARI, TAHMİN AYRIŞTIRMASI & EXCEL
    # =========================================================================
    with tabs[5]:
        sr = st.session_state["sim_results"][tgt]
        q_tgt = sr["q_target"]
        ann_tgt = sr["ann_target"]
        bvar_dc = sr["bvar_decomp"]
        tvp_dc = sr["tvp_decomp"]
        yoy_all = sr["yoy_all"]
        tvp_yoy = sr["tvp_yoy"]
        has_tvp = sr["run_tvp"]

        top_cols = st.columns([1, 1, 1, 1, 1.35])
        for idx, yr in enumerate([2027, 2028, 2029, 2030]):
            ry = ann_tgt[ann_tgt["Yil"] == yr]
            if not ry.empty:
                bv = float(ry["Medyan_pct"].iloc[0])
                lo = float(ry["P16_pct"].iloc[0])
                hi = float(ry["P84_pct"].iloc[0])
                sub_txt = f"TVP: %{float(ry['Ortho3_TVP_pct'].iloc[0]):.1f} | %68: [{lo:.1f}, {hi:.1f}]" if has_tvp else f"%68: %{lo:.1f} – %{hi:.1f}"
                render_kpi(top_cols[idx], f"{yr} Yıllık {tgt} (BVAR)", f"%{bv:.1f}", sub_txt)
        with top_cols[4]:
            xlsx_bytes = engine.build_simulation_excel(sr)
            st.write("")
            st.download_button(
                label=f"{tgt} Simülasyon Excel İndir (.xlsx)",
                data=xlsx_bytes,
                file_name=f"kosullu_simulasyon_{tgt.lower()}_raporu.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True,
                key=f"dl_xlsx_{tgt}",
            )

        res_t1, res_t2, res_t3, res_t4 = st.tabs([
            f"A) {tgt} Enflasyon Patikaları (YoY, QoQ & Yıllık)",
            f"B) {tgt} Tahmin Ayrıştırması (Forecast Decomposition)",
            "C) Diğer 10 Endojen Değişken (BASICGOOD Dahil — YoY, QoQ & Yıllık)",
            f"D) Senaryo Karşılaştırması ({len(st.session_state['saved_scenarios'][tgt])} Kayıtlı)",
        ])

        with res_t1:
            dc_y = yoy_all[yoy_all["Degisken"] == tgt]
            fig_yoy = go.Figure()
            fig_yoy.add_trace(go.Scatter(
                x=list(dc_y["Donem"]) + list(dc_y["Donem"])[::-1],
                y=list(dc_y["YoY_P84_pct"]) + list(dc_y["YoY_P16_pct"])[::-1],
                fill="toself", fillcolor="rgba(91,190,255,0.22)", line=dict(width=0), name="BVAR %68 Güven Bandı",
            ))
            fig_yoy.add_trace(go.Scatter(
                x=dc_y["Donem"], y=dc_y["YoY_Med_pct"], mode="lines+markers",
                line=dict(color=BBVA_NAVY, width=2.8), name=f"BVARX-SVO {tgt} (YoY %)",
            ))
            if has_tvp and tvp_yoy is not None:
                fig_yoy.add_trace(go.Scatter(
                    x=tvp_yoy["Donem"], y=tvp_yoy["YoY_TVP_Med_pct"], mode="lines+markers",
                    line=dict(color=BBVA_ORANGE, width=2.5, dash="dash"), name="Ortho3 TVP-Phillips CORED (YoY %)",
                ))
            bbva_fig(fig_yoy, f"Çeyreksel Frekansta Yıllık Kümülatif {tgt} Enflasyonu (YoY %, 2024Q1–2031Q4)", height=390)
            st.plotly_chart(fig_yoy, use_container_width=True)

            g_l, g_r = st.columns([1.15, 1.0])
            with g_l:
                fig_qoq = go.Figure()
                fig_qoq.add_trace(go.Scatter(
                    x=list(q_tgt["Donem"]) + list(q_tgt["Donem"])[::-1],
                    y=list(q_tgt[f"{tgt}_P84_pct"]) + list(q_tgt[f"{tgt}_P16_pct"])[::-1],
                    fill="toself", fillcolor="rgba(91,190,255,0.22)", line=dict(width=0), name="BVAR %68 Bant",
                ))
                fig_qoq.add_trace(go.Scatter(
                    x=q_tgt["Donem"], y=q_tgt[f"{tgt}_Med_pct"], mode="lines+markers",
                    line=dict(color=BBVA_NAVY, width=2.6), name="BVARX-SVO (QoQ %)",
                ))
                fig_qoq.add_trace(go.Scatter(
                    x=q_tgt["Donem"], y=q_tgt[f"{tgt}_NoPens_Med_pct"], mode="lines",
                    line=dict(color=BBVA_AQUA, width=1.9, dash="dot"), name="BVAR (Emekli Zammı=0)",
                ))
                if has_tvp and "TVP_Med_pct" in q_tgt.columns:
                    fig_qoq.add_trace(go.Scatter(
                        x=q_tgt["Donem"], y=q_tgt["TVP_Med_pct"], mode="lines+markers",
                        line=dict(color=BBVA_ORANGE, width=2.3, dash="dash"), name="Ortho3 TVP (QoQ %)",
                    ))
                bbva_fig(fig_qoq, f"Çeyreklik {tgt} Enflasyonu (QoQ %, {q_tgt['Donem'].iloc[0]}–{q_tgt['Donem'].iloc[-1]})", height=370)
                st.plotly_chart(fig_qoq, use_container_width=True)

            with g_r:
                fig_ann = go.Figure()
                fig_ann.add_trace(go.Bar(
                    x=ann_tgt["Yil"].astype(str), y=ann_tgt["Medyan_pct"], name=f"BVARX-SVO ({tgt})",
                    marker_color=BBVA_NAVY, text=ann_tgt["Medyan_pct"].map(lambda v: f"{v:.1f}%"), textposition="outside",
                ))
                if has_tvp and "Ortho3_TVP_pct" in ann_tgt.columns:
                    fig_ann.add_trace(go.Bar(
                        x=ann_tgt["Yil"].astype(str), y=ann_tgt["Ortho3_TVP_pct"], name="Ortho3 TVP-Phillips",
                        marker_color=BBVA_ORANGE, text=ann_tgt["Ortho3_TVP_pct"].map(lambda v: f"{v:.1f}%"), textposition="outside",
                    ))
                bbva_fig(fig_ann, f"Takvim Yılı Yıllık Bileşik {tgt} Karşılaştırması (%)", height=370)
                fig_ann.update_layout(barmode="group", yaxis=dict(range=[0, max(ann_tgt["Medyan_pct"]) * 1.22]))
                st.plotly_chart(fig_ann, use_container_width=True)

            st.markdown(f"#### Yıllık Bileşik {tgt} Özet Tablosu (%)")
            st.dataframe(ann_tgt.round(2), use_container_width=True, hide_index=True)
            st.markdown(f"#### Çeyreklik {tgt} (`QoQ %`) ve İma Edilen 6 Aylık Emekli Zammı Tablosu")
            st.dataframe(q_tgt.round(2), use_container_width=True, hide_index=True)

        with res_t2:
            dc_view = st.radio(
                "Tahmin Ayrıştırması Yöntemi:",
                [
                    "1) Makro Şok Bazlı (Villani FEVD Ayrıştırılmış — Sunumluk)",
                    "2) Saf Şok Ayrıştırması (Villani Denge Ayrı — ECB/BEAR Standardı)",
                    "3) Sepet Bazlı (Yapısal Cholesky Denklem Ayrıştırması)",
                ],
                horizontal=False,
                key=f"dc_view_{tgt}",
            )

            if ("Makro Şok Bazlı" in dc_view or "Saf Şok" in dc_view) and sr.get("macro_decomp_qoq") is not None:
                is_pure = "Saf Şok" in dc_view
                mq = sr["pure_decomp_qoq"] if is_pure else sr["macro_decomp_qoq"]
                my = sr["pure_decomp_yoy"] if is_pure else sr["macro_decomp_yoy"]
                m_cols_map = []
                if is_pure:
                    m_cols_map.append(("Villani_Denge_Baslangic", "Villani Denge + Başlangıç", "#CBD5E1"))
                m_cols_map.extend([
                    ("Kur_BASKET", "Kur (BASKET)", BBVA_NAVY),
                    ("Ucret_WAGE", "Ücret (WAGE)", BBVA_BLUE),
                    ("Cikti_Acigi_OGAP", "Çıktı Açığı (OGAP)", "#117A65"),
                    ("Hizmet_SERV", "Hizmet (Saf)", BBVA_AQUA),
                    ("Gida_TemelMal", "Gıda + Temel Mal (Saf)", "#27AE60"),
                    ("Enerji_Yonetilen", "Enerji + Yönetilen (Saf)", BBVA_ORANGE),
                    ("Dis_Maliyet_OIL_IMP", "Dış Maliyet (OIL+IMP)", BBVA_PURPLE),
                    ("Emekli_PENSION", "Emekli (PENSION)", BBVA_GOLD),
                    (f"{tgt}_Atalet_Oz", f"{tgt} Ataleti / Öz", "#95A5A6"),
                    ("Dis_Talep_FDEM", "Dış Talep (FDEM)", "#D5DBDB"),
                ])
                if is_pure:
                    st.caption("Kanonik Waggoner–Zha (1999) / ECB BEAR yapısal şok ayrıştırması: Villani (2009) uzun dönem dengesi + başlangıç koşulu ayrı gösterilir; renkli çubuklar yalnızca dengeden sapma yaratan yapısal şoklardır.")
                else:
                    st.caption("Dinamik katkılar Waggoner–Zha (1999) yapısal MA şok ayrıştırmasına dayanır; Villani (2009) uzun dönem dengesi sıfır-ortalamalı OGAP ve OIL hariç tutularak 8Ç FEVD ağırlıklarıyla nominal sürücülere dağıtılmıştır.")

                title_tag = "Saf Şok (Villani Denge Ayrı)" if is_pure else "Makro Şok (Villani FEVD Ayrıştırılmış)"
                if my is not None and not my.empty:
                    fig_my = go.Figure()
                    for col_k, lbl_k, clr_k in m_cols_map:
                        fig_my.add_trace(go.Bar(x=my["Donem"], y=my[col_k], name=lbl_k, marker_color=clr_k))
                    fig_my.add_trace(go.Scatter(
                        x=my["Donem"], y=my[f"{tgt}_YoY_pct"], mode="lines+markers",
                        line=dict(color="#111111", width=2.8), name=f"BVAR {tgt} YoY (%)",
                    ))
                    bbva_fig(fig_my, f"BVARX-SVO ({tgt}): Çeyreksel Frekansta Yıllık (YoY %) {title_tag}", height=440, ytitle=f"Yıllık Katkı / {tgt} (%)")
                    fig_my.update_layout(barmode="relative")
                    st.plotly_chart(fig_my, use_container_width=True)

                fig_mq = go.Figure()
                for col_k, lbl_k, clr_k in m_cols_map:
                    fig_mq.add_trace(go.Bar(x=mq["Donem"], y=mq[col_k], name=lbl_k, marker_color=clr_k))
                fig_mq.add_trace(go.Scatter(
                    x=mq["Donem"], y=mq[f"{tgt}_Mean_pct"], mode="lines+markers",
                    line=dict(color="#111111", width=2.8), name=f"BVAR {tgt} QoQ (%)",
                ))
                bbva_fig(fig_mq, f"BVARX-SVO ({tgt}): Çeyreklik (QoQ %) {title_tag}", height=430, ytitle=f"Çeyreklik Katkı / {tgt} (%)")
                fig_mq.update_layout(barmode="relative")
                st.plotly_chart(fig_mq, use_container_width=True)

                dc_tb1, dc_tb2 = st.tabs([
                    "Yıllık (YoY %) Ayrıştırma Tablosu",
                    "Çeyreklik (QoQ %) Ayrıştırma Tablosu",
                ])
                with dc_tb1:
                    if my is not None and not my.empty:
                        st.dataframe(my.round(2), use_container_width=True, hide_index=True)
                with dc_tb2:
                    st.dataframe(mq.round(2), use_container_width=True, hide_index=True)
            else:
                b_plot = pd.DataFrame({
                    "Donem": bvar_dc["Donem"],
                    "Kur (BASKET)": bvar_dc["Kur_BASKET"],
                    "Ücret (WAGE)": bvar_dc["Ucret_WAGE"],
                    "Hizmet (SERV)": bvar_dc["Hizmet_SERV"],
                    "Temel Mal (BASICGOOD)": bvar_dc["TemelMal_BASICGOOD"] if "TemelMal_BASICGOOD" in bvar_dc.columns else 0.0,
                    "Gıda (FOOD)": bvar_dc["Gida_FOOD"],
                    "Enerji + Yönetilen": bvar_dc["Enerji_ve_Yonetilen"],
                    f"{tgt} Ataleti": bvar_dc[f"{tgt}_Ataleti"],
                    "Emekli (PENSION)": bvar_dc["Emekli_PENSION"],
                    "Saf Sabit (c) + Diğer": bvar_dc["Saf_Sabit_c"] + bvar_dc["Dis_Maliyet_ve_OGAP"] + bvar_dc["FDEM_ve_Mevsimsellik"],
                })
                fig_bdc = go.Figure()
                for c in [col for col in b_plot.columns if col != "Donem"]:
                    fig_bdc.add_trace(go.Bar(x=b_plot["Donem"], y=b_plot[c], name=c, marker_color=DECOMP_PALETTE.get(c, BBVA_BLUE)))
                fig_bdc.add_trace(go.Scatter(
                    x=bvar_dc["Donem"], y=bvar_dc[f"{tgt}_Med_pct"], mode="lines+markers",
                    line=dict(color="#111111", width=2.8), name=f"BVAR {tgt} Medyan (%)",
                ))
                bbva_fig(fig_bdc, f"BVARX-SVO ({tgt}): Sepet Bazlı (Yapısal Cholesky) Tahmin Ayrıştırması (yp)", height=440, ytitle=f"Katkı / {tgt} (%)")
                fig_bdc.update_layout(barmode="relative")
                st.plotly_chart(fig_bdc, use_container_width=True)
                st.markdown(f"#### BVARX-SVO ({tgt}) Sepet Bazlı Ayrıştırma Sayısal Tablosu (Yüzde Puan)")
                st.dataframe(bvar_dc.round(2), use_container_width=True, hide_index=True)

            if has_tvp and tvp_dc is not None and not tvp_dc.empty:
                st.divider()
                t_plot = pd.DataFrame({
                    "Donem": tvp_dc["Donem"],
                    "Kur (BASKET)": tvp_dc["Kur_BASKET"],
                    "Ücret (WAGE)": tvp_dc["Ucret_WAGE"],
                    "Yönetilen (ADMPRIC)": tvp_dc["Yonetilen_ADMPRIC"],
                    "Çıktı Açığı (OGAP)": tvp_dc["Cikti_Acigi_OGAP"],
                    "Dış Maliyet (OIL+IMP)": tvp_dc["Dis_Maliyet_OIL_IMPORT"],
                    "Emekli (PENSION)": tvp_dc["Emekli_PENSION"],
                    "Saf Alt-Bileşen (u_E+u_F+u_S)": tvp_dc["Saf_u_ENERGCPI"] + tvp_dc["Saf_u_FOOD"] + tvp_dc["Saf_u_SERV"],
                    "Sabit + Atalet + Diğer": tvp_dc["Sabit_ve_Atalet"] + tvp_dc["Diger_Kontroller"],
                })
                fig_tdc = go.Figure()
                for c in [col for col in t_plot.columns if col != "Donem"]:
                    fig_tdc.add_trace(go.Bar(x=t_plot["Donem"], y=t_plot[c], name=c, marker_color=DECOMP_PALETTE.get(c, BBVA_BLUE)))
                fig_tdc.add_trace(go.Scatter(
                    x=tvp_dc["Donem"], y=tvp_dc["Tahmin_Medyan_pct"], mode="lines+markers",
                    line=dict(color="#111111", width=2.8), name="Ortho3 TVP Medyan (%)",
                ))
                bbva_fig(fig_tdc, "Alternatif Model (Ortho3 TVP-Phillips): Dinamik Tahmin Ayrıştırması (yp)", height=430, ytitle="Katkı / CORED (%)")
                fig_tdc.update_layout(barmode="relative")
                st.plotly_chart(fig_tdc, use_container_width=True)
                st.markdown("#### Ortho3 TVP-Phillips Tahmin Ayrıştırması Sayısal Tablosu (Yüzde Puan)")
                st.dataframe(tvp_dc.round(2), use_container_width=True, hide_index=True)

        with res_t3:
            v_mode = st.radio(
                "Gösterim Frekansı:",
                ["Çeyreksel Frekansta Yıllık Kümülatif (YoY %)", "Çeyreklik Değişim (QoQ %)", "Takvim Yılı Yıllık Bileşik Bar Grafikleri (%)"],
                horizontal=True,
                key=f"vmode_{tgt}",
            )
            endo_10 = [v for v in endo_names if v != tgt]
            fig_9 = make_subplots(rows=4, cols=3, subplot_titles=[f"{v} — {engine.VAR_META[v][0]}" for v in endo_10], vertical_spacing=0.08, horizontal_spacing=0.05)

            if "Bar" in v_mode:
                ann_all = sr["ann_all_endo"]
                for idx, v in enumerate(endo_10):
                    r_i, c_i = idx // 3 + 1, idx % 3 + 1
                    fig_9.add_trace(go.Bar(
                        x=ann_all["Yil"].astype(str), y=ann_all[v], marker_color=BBVA_NAVY,
                        text=ann_all[v].map(lambda val: f"{val:.1f}%"), textposition="outside", showlegend=False,
                    ), row=r_i, col=c_i)
            else:
                is_yoy = "YoY" in v_mode
                m_col = "YoY_Med_pct" if is_yoy else "Med_pct"
                l_col = "YoY_P16_pct" if is_yoy else "P16_pct"
                h_col = "YoY_P84_pct" if is_yoy else "P84_pct"
                for idx, v in enumerate(endo_10):
                    r_i, c_i = idx // 3 + 1, idx % 3 + 1
                    dv = yoy_all[yoy_all["Degisken"] == v].dropna(subset=[m_col])
                    fig_9.add_trace(go.Scatter(
                        x=list(dv["Donem"]) + list(dv["Donem"])[::-1],
                        y=list(dv[h_col]) + list(dv[l_col])[::-1],
                        fill="toself", fillcolor="rgba(91,190,255,0.22)", line=dict(width=0), showlegend=False,
                    ), row=r_i, col=c_i)
                    fig_9.add_trace(go.Scatter(
                        x=dv["Donem"], y=dv[m_col], mode="lines", line=dict(color=BBVA_BLUE, width=2.2), showlegend=False,
                    ), row=r_i, col=c_i)

            bbva_fig(fig_9, f"Diğer {len(endo_10)} Endojen Değişken Projeksiyonları ({tgt} Modeli) — {v_mode}", height=900, ytitle="")
            st.plotly_chart(fig_9, use_container_width=True)

            t_a, t_b, t_c = st.tabs([
                "Tüm Değişkenler — Yıllık Bileşik Tablo (%)",
                "Tüm Değişkenler — Çeyreksel Frekansta Yıllık (YoY %)",
                "Tüm Değişkenler — Çeyreklik (QoQ %)",
            ])
            with t_a:
                st.dataframe(sr["ann_all_endo"].round(2), use_container_width=True, hide_index=True)
            with t_b:
                st.dataframe(sr["yoy_piv"].reset_index().round(2), use_container_width=True, hide_index=True)
            with t_c:
                st.dataframe(sr["qoq_piv"].reset_index().round(2), use_container_width=True, hide_index=True)

        # --- 6D: ÇOKLU SENARYO KARŞILAŞTIRMASI ---
        with res_t4:
            sc_map = st.session_state["saved_scenarios"][tgt]
            sc_names = list(sc_map.keys())
            if len(sc_names) < 2:
                st.info("Karşılaştırma yapabilmek için **5. Koşullu Tahmin Kurulumu** sekmesinde farklı bir varsayım girip yeni bir **Senaryo Adı** ile simülasyon çalıştırın (ör. *'Yüksek Kur'* veya *'Sıkı Ücret'*).")
            ctrl1, ctrl2, ctrl3 = st.columns([2.0, 1.2, 1.1])
            sel_scens = ctrl1.multiselect(
                "Karşılaştırılacak Senaryolar:", sc_names, default=sc_names, key=f"cmp_ms_{tgt}"
            )
            base_sc = ctrl2.selectbox(
                "Baz (Referans) Senaryo:", sel_scens if sel_scens else sc_names, index=0, key=f"cmp_base_{tgt}"
            )
            with ctrl3:
                st.write("")
                if len(sc_names) > 1 and st.button("Baz Hariç Temizle", use_container_width=True, key=f"cmp_clr_{tgt}"):
                    first_k = sc_names[0]
                    st.session_state["saved_scenarios"][tgt] = {first_k: sc_map[first_k]}
                    st.rerun()

            if sel_scens:
                cmp_dict = {nm: sc_map[nm] for nm in sel_scens}
                sc_pal = [BBVA_NAVY, BBVA_ORANGE, BBVA_AQUA, BBVA_GREEN, BBVA_PURPLE, BBVA_RED, BBVA_BLUE]

                fig_cyoy = go.Figure()
                for idx, nm in enumerate(sel_scens):
                    dy = cmp_dict[nm]["yoy_all"]
                    dy = dy[dy["Degisken"] == tgt]
                    fig_cyoy.add_trace(go.Scatter(
                        x=dy["Donem"], y=dy["YoY_Med_pct"], mode="lines+markers", name=nm,
                        line=dict(color=sc_pal[idx % len(sc_pal)], width=2.8 if nm == base_sc else 2.4, dash="solid" if nm == base_sc else "dash"),
                    ))
                bbva_fig(fig_cyoy, f"Senaryo Karşılaştırması — Çeyreksel Frekansta Yıllık {tgt} (YoY %)", height=390)
                st.plotly_chart(fig_cyoy, use_container_width=True)

                cc_l, cc_r = st.columns([1.1, 1.0])
                with cc_l:
                    fig_cqoq = go.Figure()
                    for idx, nm in enumerate(sel_scens):
                        qt = cmp_dict[nm]["q_target"]
                        fig_cqoq.add_trace(go.Scatter(
                            x=qt["Donem"], y=qt[f"{tgt}_Med_pct"], mode="lines+markers", name=nm,
                            line=dict(color=sc_pal[idx % len(sc_pal)], width=2.5 if nm == base_sc else 2.2),
                        ))
                    bbva_fig(fig_cqoq, f"Çeyreklik {tgt} Patikaları (QoQ %)", height=360)
                    st.plotly_chart(fig_cqoq, use_container_width=True)

                with cc_r:
                    fig_cann = go.Figure()
                    for idx, nm in enumerate(sel_scens):
                        at = cmp_dict[nm]["ann_target"]
                        fig_cann.add_trace(go.Bar(
                            x=at["Yil"].astype(str), y=at["Medyan_pct"], name=nm,
                            marker_color=sc_pal[idx % len(sc_pal)],
                            text=at["Medyan_pct"].map(lambda v: f"{v:.1f}%"), textposition="outside",
                        ))
                    bbva_fig(fig_cann, f"Takvim Yılı Bileşik {tgt} Karşılaştırması (%)", height=360)
                    fig_cann.update_layout(barmode="group")
                    st.plotly_chart(fig_cann, use_container_width=True)

                ann_cmp = pd.DataFrame({"Yil": cmp_dict[sel_scens[0]]["ann_target"]["Yil"].tolist()})
                for nm in sel_scens:
                    ann_cmp[f"{nm} (%)"] = cmp_dict[nm]["ann_target"]["Medyan_pct"].to_numpy(float)
                base_v = cmp_dict[base_sc]["ann_target"]["Medyan_pct"].to_numpy(float)
                for nm in sel_scens:
                    if nm != base_sc:
                        ann_cmp[f"Fark: {nm} - {base_sc} (yp)"] = ann_cmp[f"{nm} (%)"].to_numpy(float) - base_v

                tbl_h, dl_h = st.columns([2.4, 1.0])
                tbl_h.markdown(f"#### Yıllık Bileşik {tgt} Senaryo Karşılaştırma ve Baz Fark Tablosu")
                cmp_xlsx = engine.build_scenario_comparison_excel(cmp_dict, base_sc, target=tgt)
                dl_h.download_button(
                    label="Karşılaştırmalı Excel İndir (.xlsx)",
                    data=cmp_xlsx,
                    file_name=f"senaryo_karsilastirma_{tgt.lower()}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True,
                    key=f"dl_cmp_{tgt}",
                )
                st.dataframe(ann_cmp.round(2), use_container_width=True, hide_index=True)

                other_v = st.selectbox(
                    "Diğer Endojen Değişkenlerde Senaryo Karşılaştır (YoY %):",
                    [v for v in endo_names if v != tgt],
                    index=2,
                    key=f"cmp_var_{tgt}",
                )
                fig_cv = go.Figure()
                for idx, nm in enumerate(sel_scens):
                    dv = cmp_dict[nm]["yoy_all"]
                    dv = dv[dv["Degisken"] == other_v].dropna(subset=["YoY_Med_pct"])
                    fig_cv.add_trace(go.Scatter(
                        x=dv["Donem"], y=dv["YoY_Med_pct"], mode="lines+markers", name=nm,
                        line=dict(color=sc_pal[idx % len(sc_pal)], width=2.4),
                    ))
                bbva_fig(fig_cv, f"{other_v} ({engine.VAR_META[other_v][0]}) — Senaryo Karşılaştırması (YoY %)", height=340)
                st.plotly_chart(fig_cv, use_container_width=True)


if __name__ == "__main__":
    main()
