import re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch
from sklearn.tree import plot_tree

from core import (
    FEATURES,
    VARIABLE_INFO,
    FEATURE_LABELS_ID,
    run_full_analysis,
)

# ---------------------------------------------------------
# KONFIGURASI HALAMAN
# ---------------------------------------------------------
st.set_page_config(
    page_title="Analisis Karakteristik Tumor Payudara",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# CACHING ANALISIS (TIDAK TRAINING ULANG TIAP PINDAH HALAMAN)
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Memuat data dan model analisis...")
def get_analysis():
    return run_full_analysis(csv_path="breast_cancer_clean.csv", model_dir="model")


res = get_analysis()
df = res["df"]


# ---------------------------------------------------------
# PALET WARNA & TEMA (LIGHT / DARK / AUTO)
# ---------------------------------------------------------
def style_plotly(fig, tokens, title, height=400):
    fig.update_layout(template=tokens["plotly_template"], title=dict(text=title, font_size=17), height=height,
        font=dict(family="Poppins", size=14, color=tokens["text"]), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=55, b=10), legend_font_color=tokens["text"],
        hoverlabel=dict(bgcolor=tokens["card"], font_color=tokens["text"]))
    fig.update_xaxes(gridcolor=tokens["grid"])
    fig.update_yaxes(gridcolor=tokens["grid"])
    return fig


def render_interpretation(cara, hasil, simpulan):
    poin = [p for p in re.split(r"(?<=\.)\s+(?=[A-Z])", hasil) if p]
    isi = "".join(f'<div class="poin"><span>{n}</span><div>{p}</div></div>' for n, p in enumerate(poin, 1))
    st.markdown(f'<div class="insight"><div class="inti"><small>INTI HASIL</small>{simpulan}</div>'
                f'<div class="grid">{isi}</div><details><summary>Cara membaca</summary>{cara}</details></div>',
                unsafe_allow_html=True)


def render_themed_decision_tree(clf, feature_names, max_depth, tokens, is_dark):
    scaler = res["models"]["Decision Tree"]["scaler"]
    T = clf.tree_
    def count(i, depth):
        if T.children_left[i] < 0 or depth == max_depth:
            return 1
        return count(T.children_left[i], depth + 1) + count(T.children_right[i], depth + 1)

    n_leaf = count(0, 0)
    fig, ax = plt.subplots(figsize=(3.0 * (max_depth + 1), 0.95 * n_leaf + 0.5))
    fig.patch.set_facecolor(tokens["bg"])
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.axis("off")
    next_leaf = [0]

    # pohon digambar mendatar: akar di kiri, hasil prediksi di kanan, sehingga kotak tidak bertumpuk
    def walk(i, depth):
        v = T.value[i][0]
        j = int(v.argmax())
        info = f"{T.n_node_samples[i]} sampel, {v[j] / v.sum():.0%} {['B', 'M'][j]}"
        x = depth
        if T.children_left[i] < 0 or depth == max_depth:
            y = -next_leaf[0]
            next_leaf[0] += 1
            text = f"{['Benign', 'Malignant'][j]}\n{info}"
            color = ["#F6D6DE", "#D9939D"][j]
        else:
            kids = [walk(c, depth + 1) for c in (T.children_left[i], T.children_right[i])]
            y = sum(k[1] for k in kids) / 2
            for k, label in zip(kids, ["Ya", "Tidak"]):
                ax.plot([x, x + 0.5, x + 0.5, k[0]], [y, y, k[1], k[1]], color="#C87D87", zorder=1)
                ax.text(x + 0.53, k[1] + 0.08, label, color=tokens["text"], fontsize=12, ha="left", va="bottom")
            f = T.feature[i]
            limit = T.threshold[i] * scaler.scale_[f] + scaler.mean_[f]
            text, color = f"{feature_names[f]}\n<= {limit:.4g} ?\n{info}", "#FFF8F6"
        ax.text(x, y, text, ha="center", va="center", fontsize=12.5, color="#2B2426", zorder=2,
                bbox=dict(boxstyle="round,pad=0.4", facecolor=color, edgecolor="#7A2E43"))
        return x, y

    walk(0, 0)
    ax.set_xlim(-0.5, max_depth + 0.5)
    ax.set_ylim(-n_leaf + 0.4, 0.6)
    return fig


def get_theme_tokens(mode: str) -> dict:
    if mode == "Dark Mode":
        return {
            "bg": "#181517",
            "card": "#252023",
            "card_border": "#3D3237",
            "sidebar_bg": "#1F1B1D",
            "text": "#F7F3F2",
            "muted": "#C9BFC2",
            "accent": "#E8A4B2",       # Soft Pink
            "accent_2": "#C87D87",     # Dusty Rose
            "burgundy": "#9E425B",
            "blush": "#3B2830",
            "benign": "#D9939D",
            "malignant": "#E85D75",
            "grid": "rgba(247, 243, 242, 0.12)",
            "plotly_template": "plotly_dark",
            "header_grad_1": "#3A1C26",
            "header_grad_2": "#5E2A3C",
            "header_grad_3": "#8F475E",
        }
    else:
        return {
            "bg": "#FAF7F5",           # Warm White
            "card": "#FFFFFF",
            "card_border": "#E9DCE0",
            "sidebar_bg": "#F5ECEF",   # Soft Blush
            "text": "#2B2426",
            "muted": "#665A5E",
            "accent": "#7A2E43",       # Burgundy
            "accent_2": "#C87D87",     # Dusty Rose
            "burgundy": "#7A2E43",
            "blush": "#F6D6DE",        # Blush Pink
            "benign": "#C87D87",
            "malignant": "#7A2E43",
            "grid": "rgba(43, 36, 38, 0.10)",
            "plotly_template": "plotly_white",
            "header_grad_1": "#6D2339",
            "header_grad_2": "#9E425B",
            "header_grad_3": "#D48898",
        }


def inject_css(theme_choice: str, tokens: dict, is_dark: bool = False):
    widget_theme_css = """
        /* Paksa latar belakang & teks elemen utama sesuai tema terpilih */
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        .main,
        .block-container {{
            background-color: var(--bg-color) !important;
            color: var(--text-color) !important;
        }}

        /* Tabel / DataFrame / Glide Data Grid */
        [data-testid="stDataFrame"],
        [data-testid="stDataFrameResizable"],
        [data-testid="stTable"],
        .stDataFrame,
        .stTable,
        div[data-testid="stDataFrame"] > div,
        div[data-testid="stDataFrame"] iframe,
        div[data-testid="stDataFrame"] [data-testid="glide-cell"],
        div[data-testid="stDataFrame"] [role="grid"],
        div[data-testid="stDataFrame"] [role="gridcell"],
        div[data-testid="stDataFrame"] [role="columnheader"],
        div[data-testid="stDataFrame"] [role="rowheader"],
        [data-testid="stTable"] td,
        [data-testid="stTable"] th {{
            background-color: var(--card-bg) !important;
            color: var(--text-color) !important;
            border-color: var(--card-border) !important;
        }}
        [data-testid="stDataFrame"] [role="columnheader"],
        [data-testid="stTable"] th {{
            background-color: var(--blush-bg) !important;
            color: var(--text-color) !important;
            font-weight: 600 !important;
        }}

        /* Selectbox, Number Input, Text Input, Dropdown Menu */
        [data-baseweb="select"] > div,
        [data-baseweb="select"] span,
        [data-baseweb="select"] svg,
        [data-baseweb="input"] > div,
        [data-baseweb="input"] input,
        input, select, textarea {{
            background-color: var(--card-bg) !important;
            color: var(--text-color) !important;
            border-color: var(--card-border) !important;
        }}
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [data-baseweb="popover"] ul,
        [data-baseweb="popover"] li,
        div[role="listbox"],
        div[role="option"] {{
            background-color: var(--card-bg) !important;
            color: var(--text-color) !important;
        }}
        div[role="option"]:hover,
        [data-baseweb="popover"] li:hover {{
            background-color: var(--blush-bg) !important;
        }}

        /* Tombol +/- pada st.number_input */
        [data-testid="stNumberInput"] button {{
            background-color: var(--blush-bg) !important;
            color: var(--text-color) !important;
            border-color: var(--card-border) !important;
        }}

        /* Tabs */
        button[data-baseweb="tab"] {{
            color: var(--muted-color) !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--accent-color) !important;
            border-bottom-color: var(--accent-color) !important;
        }}
    """

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

        :root {{
            --bg-color: {tokens['bg']};
            --card-bg: {tokens['card']};
            --card-border: {tokens['card_border']};
            --sidebar-bg: {tokens['sidebar_bg']};
            --text-color: {tokens['text']};
            --muted-color: {tokens['muted']};
            --accent-color: {tokens['accent']};
            --accent-2: {tokens['accent_2']};
            --blush-bg: {tokens['blush']};
        }}

        {widget_theme_css}

        html, body, [class*="css"], .stApp, .stMarkdown, p, li, td, th, label, input, select, textarea, button {{
            font-family: 'Poppins', sans-serif !important;
        }}

        .stApp {{
            background-color: var(--bg-color) !important;
            color: var(--text-color) !important;
            font-size: 16px !important;
        }}

        [data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}

        /* Kurangi padding atas halaman & sidebar agar konten / pilihan mode naik */
        .block-container {{
            padding-top: 1.35rem !important;
            padding-bottom: 2rem !important;
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.1rem !important;
        }}
        section[data-testid="stSidebar"] .stMarkdown {{
            margin-bottom: 0.25rem !important;
        }}
        section[data-testid="stSidebar"] hr {{
            margin-top: 0.6rem !important;
            margin-bottom: 0.65rem !important;
        }}

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {{
            background-color: var(--sidebar-bg) !important;
            border-right: 1px solid var(--card-border);
        }}
        section[data-testid="stSidebar"] * {{
            color: var(--text-color) !important;
            font-family: 'Poppins', sans-serif !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
        section[data-testid="stSidebar"] [data-testid="stSelectbox"] :is([role="group"], input), [data-testid="stSelectbox"] [role="group"] {{ background: var(--card-bg) !important; }}
        [data-testid="stSelectboxVirtualDropdown"], [data-testid="stSelectboxVirtualDropdown"] * {{ background: var(--card-bg) !important; color: var(--text-color) !important; }}
        .stTable, [data-testid="stTable"] {{ overflow-x: auto; }}
        section[data-testid="stSidebar"] .stRadio > div {{
            gap: 5px !important;
        }}
        section[data-testid="stSidebar"] .stRadio label {{
            font-size: 15.5px !important;
            font-weight: 500 !important;
            padding: 8px 14px !important;
            border-radius: 16px !important;
            border: 1px solid transparent;
            transition: all 0.2s ease;
            margin-bottom: 2px;
            background-color: transparent;
        }}
        section[data-testid="stSidebar"] .stRadio label:hover {{
            background-color: var(--blush-bg) !important;
            border-color: var(--accent-2);
        }}

        /* Hero Banner / Header Bergambar & Organik */
        .hero-banner {{
            position: relative;
            overflow: hidden;
            border-radius: 26px;
            padding: 26px 30px;
            margin-bottom: 18px;
            background:
                radial-gradient(circle at 88% 22%, rgba(246, 214, 222, 0.34) 0%, rgba(246, 214, 222, 0) 42%),
                radial-gradient(circle at 76% 85%, rgba(200, 125, 135, 0.28) 0%, rgba(200, 125, 135, 0) 45%),
                linear-gradient(125deg, {tokens['header_grad_1']} 0%, {tokens['header_grad_2']} 58%, {tokens['header_grad_3']} 100%);
            border: 1px solid var(--card-border);
            box-shadow: 0 8px 24px rgba(122, 46, 67, 0.12);
            color: #FFFFFF !important;
        }}
        .hero-content {{
            position: relative;
            z-index: 2;
            max-width: 78%;
        }}
        .hero-badge {{
            display: inline-block;
            padding: 4px 14px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.18);
            font-size: 12.5px !important;
            font-weight: 500;
            letter-spacing: 0.3px;
            margin-bottom: 10px;
            color: #FFF8FA !important;
        }}
        .main-title {{
            font-size: 30px !important;
            font-weight: 700 !important;
            color: #FFFFFF !important;
            margin-bottom: 6px !important;
            line-height: 1.25 !important;
        }}
        .main-subtitle {{
            font-size: 15.5px !important;
            font-weight: 400 !important;
            color: rgba(255, 248, 250, 0.92) !important;
            margin-bottom: 0 !important;
            line-height: 1.55 !important;
        }}
        .hero-art {{
            position: absolute;
            right: -12px;
            top: -10px;
            width: 250px;
            height: 220px;
            z-index: 1;
            pointer-events: none;
            opacity: 0.92;
        }}

        .section-title {{
            font-size: 22px !important;
            font-weight: 600 !important;
            color: var(--accent-color) !important;
            margin-top: 22px !important;
            margin-bottom: 12px !important;
            border-bottom: 2px solid var(--blush-bg);
            padding-bottom: 6px;
        }}

        /* Cards dengan sudut lebih melengkung & lembut */
        .info-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-left: 5px solid var(--accent-color);
            border-radius: 22px;
            padding: 18px 22px;
            margin-bottom: 16px;
            box-shadow: 0 4px 14px rgba(122, 46, 67, 0.05);
        }}
        .info-card h4 {{
            margin: 0 0 10px 0 !important;
            font-size: 18.5px !important;
            font-weight: 600 !important;
            color: var(--accent-color) !important;
        }}
        .info-card ul {{
            margin: 0 !important;
            padding-left: 20px !important;
            font-size: 15px !important;
            color: var(--text-color) !important;
            line-height: 1.7 !important;
        }}

        .metric-card {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 22px;
            padding: 16px 20px;
            text-align: center;
            box-shadow: 0 4px 12px rgba(122, 46, 67, 0.04);
        }}
        .metric-label {{
            font-size: 14px !important;
            color: var(--muted-color) !important;
            font-weight: 500;
            margin-bottom: 4px;
        }}
        .metric-value {{
            font-size: 25px !important;
            font-weight: 700 !important;
            color: var(--accent-color) !important;
        }}
        .metric-sub {{
            font-size: 13px !important;
            color: var(--muted-color) !important;
            margin-top: 2px;
        }}

        .interp-box {{
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-left: 4px solid var(--accent-2);
            border-radius: 20px;
            padding: 16px 22px;
            margin-top: 10px;
            margin-bottom: 22px;
            font-size: 15px !important;
            line-height: 1.65 !important;
            color: var(--text-color) !important;
        }}
        .interp-box b {{
            color: var(--accent-color) !important;
        }}

        .note-box {{
            background-color: var(--blush-bg);
            border: 1px solid var(--accent-2);
            border-radius: 20px;
            padding: 14px 20px;
            margin-top: 12px;
            margin-bottom: 18px;
            font-size: 14.5px !important;
            color: var(--text-color) !important;
        }}

        /* Input & Selectbox lebih melengkung */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div {{
            border-radius: 16px !important;
        }}

        /* Buttons lebih melengkung */
        .stButton > button {{
            background-color: var(--accent-color) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 999px !important;
            padding: 10px 24px !important;
            font-size: 15.5px !important;
            font-weight: 600 !important;
        }}
        .stButton > button:hover {{
            background-color: var(--accent-2) !important;
        }}
        .insight {{ background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 20px; overflow: hidden; margin: 8px 0 24px; }}
        .insight .inti {{ background: var(--blush-bg); padding: 14px 20px; font-size: 16.5px; font-weight: 600; }}
        .insight small {{ display: block; font-size: 12px; letter-spacing: 1.5px; color: var(--accent-color); }}
        .insight .grid, .vargrid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }}
        .insight .grid {{ padding: 14px 18px; }}
        .poin {{ display: flex; gap: 10px; font-size: 14.5px; line-height: 1.55; }}
        .poin span {{ flex: 0 0 26px; height: 26px; border-radius: 50%; background: var(--accent-color); color: var(--bg-color) !important; text-align: center; font-weight: 700; line-height: 26px; }}
        .insight details {{ padding: 0 20px 12px; font-size: 14px; color: var(--muted-color); }}
        .insight summary {{ cursor: pointer; color: var(--accent-color); font-weight: 600; }}
        .var {{ background: var(--card-bg); border: 1px solid var(--card-border); border-top: 4px solid var(--accent-2); border-radius: 18px; padding: 16px; font-size: 14px; line-height: 1.5; }}
        .var svg {{ width: 46px; height: 46px; fill: none; stroke: var(--accent-color); stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; }}
        .var h5 {{ margin: 6px 0 0; padding: 0; font-size: 17px; color: var(--accent-color); }}
        .var code {{ background: var(--blush-bg); color: var(--text-color); font-size: 12px; }}
        .var p {{ margin: 8px 0 0; }}
        .insight, .insight *, .var, .var *:not(code), .section-title, .metric-card *, .info-card *, .main-title, .main-subtitle, .hero-badge, .note-box, .note-box * {{ font-family: 'Poppins', sans-serif !important; }}
        .insight .grid {{ grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); }}
        [data-testid="stHeaderActionElements"] {{ display: none !important; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# SIDEBAR NAVIGASI & TEMA (DITEMPATKAN DI ATAS AGAR MUDAH TERLIHAT)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("#### Navigasi Dashboard")
    page = st.radio(
        "Pilih Halaman",
        [
            "Overview",
            "EDA",
            "K-Means Clustering",
            "Model Comparison",
            "Classification Analysis",
            "Error Analysis",
            "Prediction Demo",
        ],
        label_visibility="collapsed",
    )

theme_choice = "Auto"
is_dark = getattr(st.context.theme, "type", None) == "dark"

plotly_mode = "Dark Mode" if is_dark else "Light Mode"
tokens = get_theme_tokens(plotly_mode)
inject_css(theme_choice, tokens, is_dark=is_dark)


# ---------------------------------------------------------
# HEADER UTAMA BERGAMBAR & MELENGKUNG
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <svg class="hero-art" viewBox="0 0 260 220" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M58 46C96 14 166 10 212 46C256 80 258 148 214 184C172 218 106 212 64 176C22 140 20 78 58 46Z" fill="rgba(255,248,250,0.16)"/>
            <path d="M104 68C136 44 184 48 206 80C228 112 214 156 180 172C146 188 102 174 86 140C72 110 76 88 104 68Z" fill="rgba(246,214,222,0.22)"/>
            <circle cx="152" cy="112" r="34" stroke="rgba(255,255,255,0.45)" stroke-width="2" stroke-dasharray="5 5"/>
            <circle cx="152" cy="112" r="14" fill="rgba(255,255,255,0.28)"/>
            <circle cx="192" cy="76" r="7" fill="rgba(255,255,255,0.42)"/>
            <circle cx="114" cy="154" r="6" fill="rgba(255,255,255,0.36)"/>
            <circle cx="196" cy="148" r="5" fill="rgba(255,255,255,0.32)"/>
        </svg>
        <div class="hero-content">
            <div class="hero-badge">Breast Cancer Wisconsin • Clustering & Klasifikasi</div>
            <div class="main-title">Analisis Karakteristik Tumor Payudara</div>
            <div class="main-subtitle">Eksplorasi karakteristik tumor payudara menggunakan metode clustering dan klasifikasi Machine Learning untuk memahami pola karakteristik tumor serta hasil prediksi diagnosis.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Overview":
    c_info1, c_info2 = st.columns(2)
    with c_info1:
        st.markdown(
            """
            <div class="info-card">
                <h4>Informasi Dataset</h4>
                <ul>
                    <li>Breast Cancer Wisconsin Diagnostic.</li>
                    <li>569 sampel.</li>
                    <li>8 karakteristik tumor.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_info2:
        st.markdown(
            """
            <div class="info-card">
                <h4>Metode Analisis</h4>
                <ul>
                    <li>K-Means Clustering.</li>
                    <li>Decision Tree.</li>
                    <li>Random Forest.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )





# =========================================================
# HALAMAN 1: OVERVIEW
# =========================================================
if page == "Overview":
    st.markdown('<div class="section-title">Ringkasan Dataset</div>', unsafe_allow_html=True)

    n_total = len(df)
    n_b = int((df["diagnosis"] == "B").sum())
    n_m = int((df["diagnosis"] == "M").sum())

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Total Sampel</div><div class="metric-value">{n_total}</div><div class="metric-sub">0 missing, 0 duplikat</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Benign (Jinak)</div><div class="metric-value">{n_b}</div><div class="metric-sub">{n_b/n_total*100:.1f}% dari total</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Malignant (Ganas)</div><div class="metric-value">{n_m}</div><div class="metric-sub">{n_m/n_total*100:.1f}% dari total</div></div>', unsafe_allow_html=True)
    with m4:
        st.markdown('<div class="metric-card"><div class="metric-label">Pembagian Data</div><div class="metric-value">80 : 20</div><div class="metric-sub">455 Train | 114 Test</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Kenali 8 Variabel Karakteristik Tumor</div>', unsafe_allow_html=True)
    ikon = [
        '<circle cx="24" cy="24" r="18"/><path d="M24 24L40 16"/>',
        '<path d="M8 12h4M22 10h4M36 14h4M14 24h4M30 22h4M8 36h4M22 34h4M36 38h4"/>',
        '<circle cx="24" cy="24" r="18" stroke-dasharray="7 6"/>',
        '<circle cx="24" cy="24" r="18" style="fill:var(--blush-bg)"/>',
        '<path d="M6 30Q15 14 24 26T42 20"/>',
        '<rect x="10" y="10" width="28" height="28" rx="12"/><circle cx="24" cy="24" r="5"/>',
        '<path d="M8 12Q24 40 40 12"/>',
        '<path d="M8 12Q24 40 40 12"/><circle cx="16" cy="22" r="3"/><circle cx="24" cy="26" r="3"/><circle cx="32" cy="22" r="3"/>',
    ]
    kartu = "".join(f'<div class="var"><svg viewBox="0 0 48 48">{s}</svg><h5>{FEATURE_LABELS_ID[v["Variabel"]]}</h5>'
                    f'<code>{v["Variabel"]}</code><p>{v["Penjelasan"]}</p></div>' for s, v in zip(ikon, VARIABLE_INFO))
    st.markdown(f'<div class="vargrid">{kartu}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="note-box"><b>Catatan Penting:</b> Seluruh 8 variabel di atas berasal dari hasil pengukuran <b>citra digital inti sel tumor</b> (biopsi aspirasi jarum halus), bukan pengukuran langsung pada tubuh pasien.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Distribusi Diagnosis</div>', unsafe_allow_html=True)
    diag_counts = df["diagnosis"].map({"B": "Benign (Jinak)", "M": "Malignant (Ganas)"}).value_counts().reset_index()
    diag_counts.columns = ["Diagnosis", "Jumlah Sampel"]
    fig_diag = px.bar(
        diag_counts,
        x="Diagnosis",
        y="Jumlah Sampel",
        color="Diagnosis",
        text="Jumlah Sampel",
        color_discrete_map={"Benign (Jinak)": tokens["benign"], "Malignant (Ganas)": tokens["malignant"]},
    )
    fig_diag.update_traces(textposition="outside", textfont_size=14)
    st.plotly_chart(style_plotly(fig_diag, tokens, "Distribusi Kelas Diagnosis (569 Sampel)", height=400), use_container_width=True)

    render_interpretation(
        "Grafik batang ini menunjukkan jumlah sampel tumor jinak (Benign) dan tumor ganas (Malignant) dalam dataset.",
        "Terdapat 357 sampel Benign (62,7%) dan 212 sampel Malignant (37,3%). Proporsi kelas memiliki ketidakseimbangan ringan.",
        "Karena jumlah kelas tidak sepenuhnya seimbang, evaluasi model tidak cukup hanya melihat akurasi; metrik Recall untuk kelas Malignant sangat penting agar kasus tumor ganas tidak terlewat.",
    )

    st.markdown('<div class="section-title">Alur & Prosedur Analisis</div>', unsafe_allow_html=True)
    st.markdown(
        """
        1. **Eksplorasi Data (EDA):** Memeriksa kualitas data, distribusi fitur, pencilan (*outlier*), dan korelasi antar variabel.
        2. **Preprocessing Tanpa Data Leakage:** Label diubah menjadi angka (`B = 0`, `M = 1`), data dibagi 80:20 secara *stratified* (`random_state = 42`), dan `StandardScaler` hanya di-*fit* pada data latih (455 sampel).
        3. **K-Means Clustering:** Mengelompokkan data tanpa melihat label diagnosis, lalu membandingkan profil cluster dengan diagnosis asli.
        4. **Klasifikasi & Validasi:** Membandingkan 4 skenario model (*Decision Tree*, *Decision Tree + Cluster*, *Random Forest*, *Random Forest + Cluster*) menggunakan *5-Fold Stratified Cross-Validation* pada data latih, lalu dievaluasi pada data uji (114 sampel).
        5. **Analisis Kesalahan:** Memetakan pola kesalahan prediksi model utama pada masing-masing cluster.
        """
    )


# =========================================================
# HALAMAN 2: EDA
# =========================================================
elif page == "EDA":
    st.markdown('<div class="section-title">Statistik Deskriptif 8 Karakteristik Tumor</div>', unsafe_allow_html=True)
    desc_df = df[FEATURES].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(4)
    st.table(desc_df)

    render_interpretation(
        "Tabel ini merangkum nilai rata-rata (mean), simpangan baku (std), nilai minimum, median (50%), dan maksimum dari masing-masing fitur.",
        "Skala antar fitur sangat berbeda: area_mean berada di rentang 143,50 hingga 2501,00 (rata-rata 654,89), sedangkan smoothness_mean berada di rentang 0,0526 hingga 0,1634 (rata-rata 0,0964).",
        "Perbedaan skala yang sangat besar ini membuat proses standardisasi (StandardScaler) wajib dilakukan sebelum menjalankan K-Means Clustering yang berbasis jarak.",
    )

    st.markdown('<div class="section-title">Distribusi Fitur (Histogram & Boxplot per Diagnosis)</div>', unsafe_allow_html=True)
    selected_feat = st.selectbox(
        "Pilih Karakteristik Tumor untuk Dilihat Distribusinya:",
        FEATURES,
        format_func=lambda x: f"{x} — {FEATURE_LABELS_ID[x]}",
    )

    col_h, col_b = st.columns(2)
    df_plot = df.copy()
    df_plot["Diagnosis"] = df_plot["diagnosis"].map({"B": "Benign (B)", "M": "Malignant (M)"})

    with col_h:
        fig_hist = px.histogram(
            df_plot,
            x=selected_feat,
            color="Diagnosis",
            barmode="overlay",
            nbins=30,
            opacity=0.72,
            color_discrete_map={"Benign (B)": tokens["benign"], "Malignant (M)": tokens["malignant"]},
        )
        st.plotly_chart(style_plotly(fig_hist, tokens, f"Histogram: {selected_feat}", height=410), use_container_width=True)

    with col_b:
        fig_box = px.box(
            df_plot,
            x="Diagnosis",
            y=selected_feat,
            color="Diagnosis",
            color_discrete_map={"Benign (B)": tokens["benign"], "Malignant (M)": tokens["malignant"]},
        )
        st.plotly_chart(style_plotly(fig_box, tokens, f"Boxplot: {selected_feat}", height=410), use_container_width=True)

    mean_b = df.loc[df["diagnosis"] == "B", selected_feat].mean()
    mean_m = df.loc[df["diagnosis"] == "M", selected_feat].mean()
    ratio = mean_m / mean_b if mean_b != 0 else 0

    render_interpretation(
        "Histogram memperlihatkan sebaran frekuensi nilai fitur, sedangkan Boxplot menampilkan median (garis tengah kotak), sebaran kuartil, serta titik pencilan (outlier) di luar garis kumis.",
        f"Pada fitur {selected_feat}, rata-rata tumor Malignant ({mean_m:.4f}) lebih tinggi dibandingkan tumor Benign ({mean_b:.4f}), atau sekitar {ratio:.2f} kali lipat. Secara keseluruhan di seluruh fitur, perbedaan paling mencolok terlihat pada concave points_mean (rata-rata M = 0,0880 vs B = 0,0257, sekitar 3,4 kali lipat) dan fitur ukuran (radius, perimeter, area), sedangkan smoothness_mean dan texture_mean memiliki perbedaan yang lebih kecil.",
        "Tumor ganas cenderung memiliki ukuran inti sel yang lebih besar dan batas yang lebih cekung dibandingkan tumor jinak, meskipun masih terdapat area tumpang tindih dan beberapa nilai pencilan.",
    )

    st.markdown('<div class="section-title">Correlation Heatmap Antar Fitur</div>', unsafe_allow_html=True)
    corr = df[FEATURES].corr().round(2)
    fig_corr = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale=["#6B2337", "#F6D6DE", "#FAF7F5", "#D9939D", "#7A2E43"],
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    st.plotly_chart(style_plotly(fig_corr, tokens, "Matriks Korelasi Antar 8 Karakteristik Tumor", height=520), use_container_width=True)

    render_interpretation(
        "Angka mendekati +1,00 menunjukkan hubungan searah yang sangat kuat antar dua fitur, sedangkan angka mendekati 0 menunjukkan hubungan yang lemah.",
        "Fitur radius_mean, perimeter_mean, dan area_mean memiliki korelasi hampir sempurna (0,99 hingga 1,00) karena ketiganya sama-sama mengukur ukuran tumor. Fitur concavity_mean dan concave points_mean juga berkorelasi sangat kuat (0,92).",
        "Multikolinearitas tinggi pada fitur ukuran membuat kontribusi ukuran terbagi di antara tiga variabel pada Feature Importance Random Forest dan memberi bobot lebih besar pada aspek ukuran dalam perhitungan jarak K-Means.",
    )


# =========================================================
# HALAMAN 3: K-MEANS CLUSTERING
# =========================================================
elif page == "K-Means Clustering":
    st.markdown('<div class="section-title">Penentuan Jumlah Cluster (Elbow Method & Silhouette Score)</div>', unsafe_allow_html=True)
    tabel_k = res["tabel_k"]

    c_el, c_sil = st.columns(2)
    with c_el:
        fig_el = px.line(tabel_k, x="K", y="WCSS", markers=True)
        fig_el.update_traces(line=dict(color=tokens["accent"], width=3), marker=dict(size=9))
        st.plotly_chart(style_plotly(fig_el, tokens, "Elbow Method (WCSS vs K)", height=390), use_container_width=True)
    with c_sil:
        fig_sil = px.line(tabel_k, x="K", y="Silhouette", markers=True)
        fig_sil.update_traces(line=dict(color=tokens["accent_2"], width=3), marker=dict(size=9))
        st.plotly_chart(style_plotly(fig_sil, tokens, "Silhouette Score vs K", height=390), use_container_width=True)

    render_interpretation(
        "Elbow Method mencari titik patahan (siku) penurunan WCSS yang mulai melandai, sedangkan Silhouette Score mengukur seberapa rapat dan terpisah cluster (semakin mendekati 1 semakin baik).",
        "Silhouette Score tertinggi dicapai pada K = 2 sebesar 0,449 dan turun cukup jauh pada K = 3 menjadi 0,319. Kurva Elbow tidak menunjukkan siku yang sangat tajam.",
        "Jumlah cluster K = 2 dipilih terutama berdasarkan nilai Silhouette Score tertinggi, yang juga selaras dengan dua kelompok alami karakteristik tumor.",
    )

    st.markdown('<div class="section-title">Evaluasi Clustering (K = 2 pada Data Train)</div>', unsafe_allow_html=True)
    cm = res["clustering_metrics"]
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Silhouette Score</div><div class="metric-value">{cm["Silhouette"]:.4f}</div></div>', unsafe_allow_html=True)
    with e2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Davies-Bouldin</div><div class="metric-value">{cm["Davies-Bouldin"]:.4f}</div></div>', unsafe_allow_html=True)
    with e3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Calinski-Harabasz</div><div class="metric-value">{cm["Calinski-Harabasz"]:.2f}</div></div>', unsafe_allow_html=True)
    with e4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">ARI vs Diagnosis</div><div class="metric-value">{cm["ARI vs Diagnosis"]:.4f}</div></div>', unsafe_allow_html=True)

    render_interpretation(
        "Silhouette lebih tinggi dan Davies-Bouldin lebih rendah menandakan pemisahan cluster yang lebih baik. ARI (Adjusted Rand Index) mengukur kesesuaian hasil cluster tanpa label dengan diagnosis asli.",
        "Nilai Silhouette 0,4491 dan Davies-Bouldin 0,9378 menunjukkan kedua cluster cukup terpisah namun masih memiliki area tumpang tindih. Nilai ARI sebesar 0,6753 menunjukkan kesesuaian yang cukup kuat dengan diagnosis asli, meskipun tidak identik.",
        "K-Means mampu menangkap pola alami tumor tanpa melihat label diagnosis, tetapi masih diperlukan klasifikasi terawasi untuk memprediksi diagnosis secara lebih akurat.",
    )

    st.markdown('<div class="section-title">Visualisasi PCA 2D: Hasil K-Means vs Diagnosis Asli</div>', unsafe_allow_html=True)
    pca_df = res["pca_df"]
    var_ratio = res["pca_var_ratio"]

    p1, p2 = st.columns(2)
    with p1:
        fig_pca_cl = px.scatter(
            pca_df, x="PC1", y="PC2", color="Cluster",
            color_discrete_map={"Cluster 0": tokens["benign"], "Cluster 1": tokens["malignant"]},
            opacity=0.82,
        )
        st.plotly_chart(style_plotly(fig_pca_cl, tokens, "Hasil K-Means Clustering (PCA 2D)", height=420), use_container_width=True)
    with p2:
        fig_pca_dg = px.scatter(
            pca_df, x="PC1", y="PC2", color="Diagnosis",
            color_discrete_map={"Benign (B)": tokens["benign"], "Malignant (M)": tokens["malignant"]},
            opacity=0.82,
        )
        st.plotly_chart(style_plotly(fig_pca_dg, tokens, "Diagnosis Asli (PCA 2D)", height=420), use_container_width=True)

    render_interpretation(
        "PCA mereduksi 8 dimensi fitur menjadi 2 sumbu utama (PC1 dan PC2) agar pola pengelompokan data dapat dilihat secara visual.",
        f"Dua komponen PCA menjelaskan {var_ratio.sum()*100:.1f}% total variansi data (PC1: {var_ratio[0]*100:.1f}%, PC2: {var_ratio[1]*100:.1f}%). Batas pemisahan Cluster 0 dan Cluster 1 tampak sangat mirip dengan pemisahan Benign dan Malignant, dengan percampuran terutama di area perbatasan.",
        "Visualisasi PCA cukup mewakili struktur data asli dan memperlihatkan bahwa sebagian kecil tumor ganas berada dekat dengan wilayah tumor jinak.",
    )

    st.markdown('<div class="section-title">Profil Cluster & Crosstab terhadap Diagnosis</div>', unsafe_allow_html=True)
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Distribusi Jumlah & Persentase Diagnosis per Cluster (Data Train)**")
        st.table(res["crosstab_count"])
        st.table(res["crosstab_pct"])
    with t2:
        st.markdown("**Rata-rata 8 Karakteristik per Cluster (Data Train)**")
        st.table(res["cluster_profile"].round(4))

    render_interpretation(
        "Tabel kiri menunjukkan komposisi diagnosis Benign (B) dan Malignant (M) pada masing-masing cluster, sedangkan tabel kanan menampilkan rata-rata fitur pada tiap cluster.",
        "Cluster 0 (319 data) memiliki ukuran tumor lebih kecil (radius_mean 12,40) dan kecekungan rendah; 88,40% di antaranya Benign, tetapi masih terdapat 37 kasus Malignant (11,60%). Cluster 1 (136 data) memiliki ukuran besar (radius_mean 18,30) dan kecekungan tinggi, dengan 97,79% merupakan Malignant (133 dari 136 sampel).",
        "Cluster 1 sangat kuat mengarah ke profil tumor ganas, sedangkan Cluster 0 tidak boleh langsung dianggap jinak karena masih mengandung 11,60% tumor ganas.",
    )


# =========================================================
# HALAMAN 4: MODEL COMPARISON
# =========================================================
elif page == "Model Comparison":
    st.markdown('<div class="section-title">Perbandingan 4 Skenario Model (5-Fold Cross-Validation & Data Test)</div>', unsafe_allow_html=True)
    hasil_cv = res["hasil_cv"].round(4)
    hasil_test = res["hasil_test"].round(4)

    tab_cv, tab_test = st.tabs(["5-Fold Cross-Validation (Data Train)", "Evaluasi Data Test (114 Sampel)"])

    with tab_cv:
        st.table(hasil_cv)
        cv_long = hasil_cv.reset_index().melt(id_vars="index", var_name="Metrik", value_name="Skor")
        cv_long.columns = ["Skenario Model", "Metrik", "Skor"]
        fig_cv = px.bar(
            cv_long, x="Metrik", y="Skor", color="Skenario Model", barmode="group",
            color_discrete_sequence=["#D9939D", "#E8B4BC", "#7A2E43", "#A6536A"],
        )
        fig_cv.update_yaxes(range=[0.80, 1.0])
        st.plotly_chart(style_plotly(fig_cv, tokens, "Perbandingan Metrik 5-Fold Cross-Validation", height=430), use_container_width=True)

    with tab_test:
        st.table(hasil_test)
        test_long = hasil_test.reset_index().melt(id_vars="index", var_name="Metrik", value_name="Skor")
        test_long.columns = ["Skenario Model", "Metrik", "Skor"]
        fig_test = px.bar(
            test_long, x="Metrik", y="Skor", color="Skenario Model", barmode="group",
            color_discrete_sequence=["#D9939D", "#E8B4BC", "#7A2E43", "#A6536A"],
        )
        fig_test.update_yaxes(range=[0.80, 1.0])
        st.plotly_chart(style_plotly(fig_test, tokens, "Perbandingan Metrik pada Data Test", height=430), use_container_width=True)

    render_interpretation(
        "Grafik dan tabel membandingkan empat skenario: Decision Tree, Decision Tree + Cluster, Random Forest, dan Random Forest + Cluster pada 5 metrik utama (Accuracy, Precision, Recall, F1, ROC-AUC).",
        "Pada 5-Fold Cross-Validation (dasar pemilihan model), Random Forest tanpa fitur cluster unggul dengan F1 tertinggi (0,9248) dan ROC-AUC tertinggi (0,9854). Pada data test, Random Forest mencapai Accuracy 92,11%, Recall 88,10%, dan ROC-AUC 0,9864. Meskipun Random Forest + Cluster terlihat lebih tinggi di data test (95,61%), selisihnya hanya 4 sampel dan berlawanan dengan hasil Cross-Validation.",
        "Random Forest (tanpa fitur cluster) ditetapkan sebagai model utama sesuai prosedur evaluasi yang bebas data leakage. Penambahan label cluster tidak terbukti memperbaiki performa secara konsisten karena dibentuk dari fitur yang sama.",
    )


# =========================================================
# HALAMAN 5: CLASSIFICATION ANALYSIS
# =========================================================
elif page == "Classification Analysis":
    st.markdown('<div class="section-title">Confusion Matrix (Data Test: 114 Sampel)</div>', unsafe_allow_html=True)
    selected_model = st.selectbox("Pilih Skenario Model:", list(res["conf_matrices"].keys()), index=2)
    cm_mat = res["conf_matrices"][selected_model]
    tn, fp, fn, tp = cm_mat.ravel()

    fig_cm = px.imshow(
        cm_mat,
        text_auto=True,
        x=["Prediksi Benign (B)", "Prediksi Malignant (M)"],
        y=["Aktual Benign (B)", "Aktual Malignant (M)"],
        color_continuous_scale=["#FAF7F5", "#E8A4B2", "#7A2E43"],
    )
    fig_cm.update_traces(textfont_size=18)
    st.plotly_chart(style_plotly(fig_cm, tokens, f"Confusion Matrix — {selected_model}", height=410), use_container_width=True)

    render_interpretation(
        "Diagonal utama (kiri atas dan kanan bawah) menunjukkan prediksi benar, sedangkan sel di luar diagonal adalah kesalahan prediksi (False Positive dan False Negative).",
        f"Pada {selected_model}, terdapat {tn} True Negative (jinak diprediksi jinak) dan {tp} True Positive (ganas diprediksi ganas). Kesalahan terdiri dari {fp} False Positive (jinak diprediksi ganas) dan {fn} False Negative (ganas diprediksi jinak). Untuk model utama Random Forest, 5 dari 42 tumor ganas terlewat (Recall 88,10%).",
        "Dalam konteks medis, False Negative adalah kesalahan paling berisiko karena tumor ganas tidak terdeteksi. Pengaturan threshold di bawah 0,5 dapat dipertimbangkan melalui Cross-Validation untuk menaikkan Recall.",
    )

    st.markdown('<div class="section-title">ROC Curve & AUC</div>', unsafe_allow_html=True)
    fig_roc = go.Figure()
    roc_colors = ["#D9939D", "#B86B77", "#7A2E43", "#4A1525"]
    for idx, (m_name, rdata) in enumerate(res["roc_data"].items()):
        fig_roc.add_trace(
            go.Scatter(
                x=rdata["fpr"],
                y=rdata["tpr"],
                mode="lines",
                name=f"{m_name} (AUC = {rdata['auc']:.3f})",
                line=dict(width=3, color=roc_colors[idx % len(roc_colors)]),
            )
        )
    fig_roc.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Guess (0.500)", line=dict(dash="dash", color="gray"))
    )
    fig_roc.update_xaxes(title="False Positive Rate")
    fig_roc.update_yaxes(title="True Positive Rate (Recall)")
    st.plotly_chart(style_plotly(fig_roc, tokens, "Kurva ROC Semua Skenario Model", height=440), use_container_width=True)

    render_interpretation(
        "Kurva ROC menunjukkan keseimbangan antara True Positive Rate dan False Positive Rate pada berbagai ambang batas (threshold). Semakin melengkung ke pojok kiri atas (AUC mendekati 1,0), semakin baik kemampuan pemisahan model.",
        "Random Forest mencapai AUC 0,986 (dan Random Forest + Cluster 0,984), jauh melampaui Decision Tree (0,887).",
        "Random Forest memiliki kemampuan diskriminasi yang sangat tinggi dalam membedakan tumor jinak dan tumor ganas.",
    )

    st.markdown('<div class="section-title">Feature Importance (Random Forest)</div>', unsafe_allow_html=True)
    imp_df = res["rf_importance"].reset_index()
    imp_df.columns = ["Fitur", "Importance"]
    fig_imp = px.bar(
        imp_df.sort_values("Importance", ascending=True),
        x="Importance",
        y="Fitur",
        orientation="h",
        text=imp_df.sort_values("Importance", ascending=True)["Importance"].round(4),
        color="Importance",
        color_continuous_scale=["#F6D6DE", "#C87D87", "#7A2E43"],
    )
    fig_imp.update_traces(textposition="outside")
    st.plotly_chart(style_plotly(fig_imp, tokens, "Tingkat Kontribusi Fitur pada Random Forest", height=430), use_container_width=True)

    render_interpretation(
        "Semakin panjang batang ke kanan, semakin sering dan besar kontribusi fitur tersebut dalam membantu pohon-pohon Random Forest membuat keputusan.",
        "concave points_mean menjadi fitur paling dominan (0,2205), diikuti perimeter_mean (0,1715), area_mean (0,1559), radius_mean (0,1520), dan concavity_mean (0,1441). Sebaliknya, smoothness_mean (0,0357) dan texture_mean (0,0580) berkontribusi paling kecil.",
        "Model paling mengandalkan tingkat titik cekung dan ukuran inti sel untuk membedakan tumor. Nilai importance ini menunjukkan pola yang dipakai model, bukan hubungan sebab-akibat medis.",
    )

    st.markdown('<div class="section-title">Visualisasi Sederhana Decision Tree</div>', unsafe_allow_html=True)
    display_depth = st.slider("Kedalaman pohon yang ditampilkan (hanya untuk visualisasi, model asli tetap max_depth=4):", 2, 4, 3)
    fig_dt = render_themed_decision_tree(
        res["models"]["Decision Tree"]["clf"],
        feature_names=FEATURES,
        max_depth=display_depth,
        tokens=tokens,
        is_dark=is_dark,
    )
    st.pyplot(fig_dt)
    plt.close(fig_dt)

    render_interpretation(
        "Baca dari kiri ke kanan. B berarti Benign dan M berarti Malignant. Setiap kotak menunjukkan aturan pemisahan (nilai batas dalam satuan asli). Cabang Ya memenuhi kondisi dan cabang Tidak tidak memenuhinya.",
        "Akar pohon dimulai dari fitur yang paling memisahkan kedua kelas, lalu bercabang ke fitur ukuran dan bentuk lainnya. Kedalaman tampilan dapat disederhanakan agar mudah dibaca tanpa mengubah model asli (max_depth=4) yang dievaluasi.",
        "Visualisasi pohon membantu orang awam melihat bagaimana model mengambil keputusan secara bertahap berdasarkan karakteristik tumor.",
    )


# =========================================================
# HALAMAN 6: ERROR ANALYSIS
# =========================================================
elif page == "Error Analysis":
    st.markdown('<div class="section-title">Analisis Kesalahan Prediksi per Cluster (Random Forest)</div>', unsafe_allow_html=True)
    err_summary = res["err_summary"]
    err_df = res["err_df"]

    st.table(err_summary.set_index("Cluster"))

    err_plot = err_summary.copy()
    err_plot["Kelompok"] = "Cluster " + err_plot["Cluster"].astype(str) + " | Aktual " + err_plot["Aktual"]
    fig_err = px.bar(
        err_plot,
        x="Kelompok",
        y=["jumlah_data", "jumlah_salah"],
        barmode="group",
        color_discrete_map={"jumlah_data": tokens["benign"], "jumlah_salah": tokens["malignant"]},
        labels={"value": "Jumlah Sampel", "variable": "Keterangan"},
    )
    st.plotly_chart(style_plotly(fig_err, tokens, "Jumlah Data vs Jumlah Kesalahan Prediksi per Cluster", height=420), use_container_width=True)

    render_interpretation(
        "Tabel dan grafik memetakan berapa banyak sampel data test yang salah diprediksi oleh model utama (Random Forest) berdasarkan cluster K-Means dan diagnosis aslinya.",
        "Dari total 9 kesalahan Random Forest pada 114 data test, seluruh 5 kasus False Negative (tumor ganas diprediksi jinak) terjadi di Cluster 0 (5 dari 11 kasus Malignant di Cluster 0, atau 45,45%). Sebaliknya, seluruh 31 kasus Malignant di Cluster 1 berhasil terdeteksi 100% tanpa kesalahan.",
        "Hasil clustering berguna sebagai penanda kewaspadaan: tumor ganas yang profil fisiknya menyerupai tumor jinak (masuk Cluster 0) merupakan sumber utama kesalahan model.",
    )

    st.markdown('<div class="section-title">Daftar Sampel yang Salah Diprediksi (Data Test)</div>', unsafe_allow_html=True)
    wrong_samples = err_df[err_df["Salah"]][["Cluster", "Aktual", "Prediksi", "Probabilitas_M", "Status", "radius_mean", "concave points_mean", "concavity_mean"]].round(4)
    st.table(wrong_samples)


# =========================================================
# HALAMAN 7: PREDICTION DEMO
# =========================================================
elif page == "Prediction Demo":
    st.markdown('<div class="section-title">Simulasi Prediksi Karakteristik Tumor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="note-box"><b>Disclaimer Edukasi:</b> Fitur prediksi ini menggunakan model Random Forest yang dilatih dari dataset Breast Cancer Wisconsin hanya untuk tujuan <b>pembelajaran dan edukasi</b>, bukan sebagai alat diagnosis medis.</div>',
        unsafe_allow_html=True,
    )

    col_in1, col_in2 = st.columns(2)
    user_input = {}
    for idx, feat in enumerate(FEATURES):
        f_min = float(df[feat].min())
        f_max = float(df[feat].max())
        f_med = float(df[feat].median())
        target_col = col_in1 if idx < 4 else col_in2
        with target_col:
            user_input[feat] = st.number_input(
                f"{FEATURE_LABELS_ID[feat]} ({feat})",
                min_value=0.0,
                max_value=round(f_max * 1.5, 4),
                value=round(f_med, 4),
                step=round((f_max - f_min) / 100, 4) if (f_max - f_min) > 0 else 0.01,
                format="%.4f",
            )

    if st.button("Prediksi Diagnosis"):
        input_df = pd.DataFrame([user_input])[FEATURES]
        rf_model = res["models"]["Random Forest"]
        pred = int(rf_model.predict(input_df)[0])
        proba = rf_model.predict_proba(input_df)[0]
        prob_b, prob_m = float(proba[0]), float(proba[1])

        cl_pred = int(res["kmeans"].predict(res["scaler"].transform(input_df))[0])
        label_hasil = "Malignant (Ganas)" if pred == 1 else "Benign (Jinak)"

        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Hasil Prediksi</div><div class="metric-value">{label_hasil}</div></div>', unsafe_allow_html=True)
        with r2:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Probabilitas Malignant</div><div class="metric-value">{prob_m*100:.1f}%</div><div class="metric-sub">Benign: {prob_b*100:.1f}%</div></div>', unsafe_allow_html=True)
        with r3:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Kelompok K-Means</div><div class="metric-value">Cluster {cl_pred}</div></div>', unsafe_allow_html=True)

        render_interpretation(
            "Model Random Forest memproses 8 nilai input menggunakan StandardScaler yang sama seperti saat pelatihan, lalu menghasilkan kelas prediksi beserta probabilitasnya.",
            f"Berdasarkan nilai yang dimasukkan, model memprediksi kelas {label_hasil} dengan probabilitas Malignant sebesar {prob_m*100:.1f}% dan Benign sebesar {prob_b*100:.1f}%, serta menempatkan profil ini ke dalam Cluster {cl_pred}.",
            "Hasil ini merupakan estimasi statistik berbasis pola data historis dan tetap harus dikonfirmasi melalui pemeriksaan tenaga medis profesional.",
        )
