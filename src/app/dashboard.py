"""
DEPRECATED — legacy monolithic Streamlit dashboard.

The active application is the modular package at:
    src/app/dashboard/main.py

Run the active app with:
    streamlit run src/app/dashboard/main.py

This file is kept for reference only and is not imported by any active code.
"""
# fmt: off  # noqa: E402

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import shap
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import KF_CLIFF_THRESHOLD, SHAP_SAMPLE_SIZE
from src.utils.helpers import ensure_lap_time_seconds
from src.data.processor import (
    build_feature_matrix, get_feature_columns,
    prepare_X_y, prepare_X_y_multiclass,
)
from src.data.labeler import add_strategic_labels
from src.models.degradation import fit_degradation_rates, get_compound_deg_summary
from src.models.degradation_kalman import fit_kalman_per_stint

# ─── 1. THEME TOKENS ──────────────────────────────────────────────────────
COLORS = {
    "bg":         "#0F0F0F",
    "surface":    "#1A1A1A",
    "surface_2":  "#212121",
    "line":       "#2A2A2A",
    "text":       "#FFFFFF",
    "text_2":     "#888888",
    "text_3":     "#5A5A5A",
    "accent":     "#E8002D",
    "accent_hot": "#FF1801",
    "soft":       "#E8002D",
    "medium":     "#FFF200",
    "hard":       "#EBEBEB",
    "inter":      "#39B54A",
    "wet":        "#0067FF",
}
COMPOUND_COLOR = {
    "SOFT": COLORS["soft"], "MEDIUM": COLORS["medium"],
    "HARD": COLORS["hard"], "INTERMEDIATE": COLORS["inter"], "WET": COLORS["wet"],
}
COMPOUND_NAMES = {0: "No pit", 1: "SOFT", 2: "MEDIUM", 3: "HARD"}

# ─── 2. CUSTOM CSS ────────────────────────────────────────────────────────
CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@300;400;600;700;900&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ── Design-system tokens ── */
:root {{
  --tx-fast:   150ms ease-in-out;
  --tx-normal: 200ms ease-out;
  --shadow-card:       0 1px 3px rgba(0,0,0,0.5), 0 1px 2px rgba(0,0,0,0.4);
  --shadow-card-hover: 0 0 0 1px {COLORS['accent']}40, 0 4px 16px {COLORS['accent']}20;
  --shadow-glow:       0 0 12px {COLORS['accent']}30;
}}

html, body, [class*="css"] {{
  font-family: "Titillium Web", -apple-system, BlinkMacSystemFont, sans-serif;
  color: {COLORS['text']};
}}
.stApp {{ background: {COLORS['bg']}; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 100% !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}

/* ── Scrollbar ── */
::-webkit-scrollbar {{ width: 4px; height: 4px; }}
::-webkit-scrollbar-track {{ background: {COLORS['bg']}; }}
::-webkit-scrollbar-thumb {{ background: {COLORS['line']}; border-radius: 2px; }}
::-webkit-scrollbar-thumb:hover {{ background: {COLORS['accent']}; }}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
  background: #0b0b0b !important;
  border-right: 1px solid {COLORS['line']};
  width: 300px !important;
}}
section[data-testid="stSidebar"] > div {{ padding-top: 1.2rem; }}
section[data-testid="stSidebar"] label {{
  color: {COLORS['text_2']} !important;
  font-size: 10px !important;
  letter-spacing: 0.22em !important;
  text-transform: uppercase !important;
  font-weight: 600 !important;
}}
/* Sidebar section headings */
section[data-testid="stSidebar"] .stMarkdown p strong {{
  display: block;
  font-size: 9.5px !important;
  letter-spacing: 0.26em !important;
  color: {COLORS['text_3']} !important;
  text-transform: uppercase !important;
  margin-top: 18px;
  margin-bottom: 4px;
  padding-bottom: 4px;
  border-bottom: 1px solid {COLORS['line']};
}}
div[data-baseweb="select"] > div {{
  background: {COLORS['surface']} !important;
  border: 1px solid {COLORS['line']} !important;
  border-radius: 0 !important;
  color: {COLORS['text']} !important;
  transition: border-color var(--tx-fast);
}}
div[data-baseweb="select"] > div:hover {{ border-color: {COLORS['text_3']} !important; }}
input, textarea {{
  background: {COLORS['surface']} !important;
  color: {COLORS['text']} !important;
  border-radius: 0 !important;
}}
div[data-baseweb="slider"] > div > div > div {{ background: {COLORS['accent']} !important; }}
div[data-baseweb="slider"] div[role="slider"] {{ background: {COLORS['text']} !important; }}

/* ── Radio as segmented control ── */
div[role="radiogroup"] {{
  display: flex !important; gap: 0 !important;
  border: 1px solid {COLORS['line']};
  background: {COLORS['surface']};
}}
div[role="radiogroup"] > label {{
  flex: 1 !important; margin: 0 !important;
  padding: 7px 6px !important;
  border-right: 1px solid {COLORS['line']};
  border-bottom: 2px solid transparent;
  text-align: center; cursor: pointer;
  font-size: 10.5px !important;
  letter-spacing: 0.1em !important;
  text-transform: uppercase;
  color: {COLORS['text_2']} !important;
  transition: background var(--tx-fast), color var(--tx-fast), border-bottom-color var(--tx-fast);
  position: relative;
}}
div[role="radiogroup"] > label:last-child {{ border-right: 0; }}
div[role="radiogroup"] > label:has(input:checked) {{
  background: rgba(255,255,255,0.06) !important;
  color: {COLORS['text']} !important;
  font-weight: 700;
  border-bottom-color: {COLORS['accent']} !important;
}}
div[role="radiogroup"] > label:not(:has(input:checked)):hover {{
  background: rgba(255,255,255,0.04) !important;
  color: rgba(255,255,255,0.75) !important;
  border-bottom-color: rgba(232,0,45,0.35) !important;
}}
div[role="radiogroup"] > label > div:first-child {{ display: none; }}

div[data-baseweb="checkbox"] label p {{ color: {COLORS['text_2']} !important; font-size: 12px !important; }}

/* ── Buttons ── */
.stButton > button {{
  background: {COLORS['accent']} !important;
  color: #fff !important;
  border: none !important; border-radius: 0 !important;
  padding: 12px !important;
  font-weight: 700 !important;
  letter-spacing: 0.18em !important;
  text-transform: uppercase !important;
  font-size: 11px !important;
  width: 100%;
  border-left: 4px solid {COLORS['accent_hot']} !important;
  transition: background var(--tx-fast), box-shadow var(--tx-fast);
}}
.stButton > button:hover {{
  background: {COLORS['accent_hot']} !important;
  box-shadow: var(--shadow-glow);
}}

/* ── Tabs ── */
div[data-baseweb="tab-list"] {{
  background: #141414;
  border-bottom: 1px solid {COLORS['line']};
  gap: 0 !important;
  padding: 0 12px;
}}
button[data-baseweb="tab"] {{
  background: transparent !important;
  color: {COLORS['text_2']} !important;
  padding: 14px 18px !important;
  font-size: 12px !important;
  letter-spacing: 0.14em !important;
  text-transform: uppercase !important;
  font-weight: 600 !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  transition: color var(--tx-fast), background var(--tx-fast);
}}
button[data-baseweb="tab"]:not([aria-selected="true"]):hover {{
  color: #bbbbbb !important;
  background: rgba(255,255,255,0.04) !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
  color: {COLORS['text']} !important;
  border-bottom-color: {COLORS['accent']} !important;
}}

/* ── KPI cards (gradient tint from section-cards pattern) ── */
.kpi-card {{
  background: linear-gradient(to top, rgba(232,0,45,0.035), {COLORS['surface']});
  border: 1px solid {COLORS['line']};
  border-left: 3px solid {COLORS['accent']};
  padding: 14px 16px;
  height: 100%;
  box-shadow: var(--shadow-card);
  transition: border-left-color var(--tx-fast), box-shadow var(--tx-fast), background var(--tx-fast);
}}
.kpi-card:hover {{
  border-left-color: {COLORS['accent_hot']};
  box-shadow: var(--shadow-card-hover);
  background: linear-gradient(to top, rgba(232,0,45,0.06), {COLORS['surface_2']});
}}

/* ── Trend delta badge (section-cards CardAction > Badge pattern) ── */
.kpi-delta {{
  display: inline-flex; align-items: center; gap: 3px;
  font-family: "JetBrains Mono", monospace;
  font-size: 10px; font-weight: 700;
  letter-spacing: 0.04em; padding: 2px 7px;
  border-radius: 2px; white-space: nowrap;
}}
.kpi-delta--up {{
  background: rgba(57,181,74,0.14);
  color: #39B54A;
  border: 1px solid rgba(57,181,74,0.28);
}}
.kpi-delta--down {{
  background: rgba(232,0,45,0.10);
  color: {COLORS['accent']};
  border: 1px solid rgba(232,0,45,0.24);
}}
.kpi-delta--neutral {{
  background: rgba(255,255,255,0.06);
  color: {COLORS['text_2']};
  border: 1px solid rgba(255,255,255,0.10);
}}

/* ── 3-stat footer row (bar-chart-card pattern) ── */
.stat-row {{
  display: grid;
  border-top: 1px solid {COLORS['line']};
  margin-top: 12px;
}}
.stat-row-cell {{
  padding: 8px 10px; text-align: center;
  border-right: 1px solid {COLORS['line']};
}}
.stat-row-cell:last-child {{ border-right: 0; }}
.stat-row-label {{
  font-size: 9.5px; letter-spacing: 0.14em; text-transform: uppercase;
  color: {COLORS['text_3']}; margin-bottom: 3px;
}}
.stat-row-value {{
  font-family: "JetBrains Mono", monospace;
  font-size: 13px; font-weight: 600; color: {COLORS['text']};
  tabular-nums: ;
}}
.kpi-label {{
  font-size: 10px; letter-spacing: 0.2em; color: {COLORS['text_2']};
  text-transform: uppercase;
  display: flex; justify-content: space-between; margin-bottom: 6px;
}}
.kpi-label .unit {{ color: {COLORS['text_3']}; }}
.kpi-value {{
  font-family: "JetBrains Mono", monospace;
  font-size: 30px; font-weight: 600; letter-spacing: -0.02em;
  line-height: 1; color: #fff;
}}
.kpi-value .sub {{ font-size: 14px; color: {COLORS['text_2']}; margin-left: 4px; font-weight: 500; }}
.kpi-value.accent {{ color: {COLORS['accent']}; }}
.kpi-value.warn   {{ color: {COLORS['medium']}; }}
.kpi-foot {{
  display: flex; justify-content: space-between;
  font-size: 10.5px; color: {COLORS['text_2']};
  font-family: "JetBrains Mono", monospace; margin-top: 8px;
}}

/* ── Section cards ── */
.section-card {{
  background: {COLORS['surface']};
  border: 1px solid {COLORS['line']};
  border-left: 3px solid {COLORS['accent']};
  padding: 18px 20px; margin: 14px 0;
  box-shadow: var(--shadow-card);
  transition: box-shadow var(--tx-fast);
}}
.section-card:hover {{ box-shadow: 0 0 8px {COLORS['accent']}18; }}
.section-head {{
  display: flex; justify-content: space-between;
  padding-bottom: 12px; border-bottom: 1px solid {COLORS['line']};
  margin-bottom: 14px;
}}
.section-title {{
  font-size: 11px; letter-spacing: 0.2em; text-transform: uppercase;
  color: {COLORS['text_2']}; font-weight: 700;
}}
.section-sub {{ font-size: 13px; font-weight: 600; color: {COLORS['text']}; margin-top: 3px; }}

/* ── Compound badges ── */
.cbadge {{
  display: inline-flex; align-items: center; gap: 6px;
  font-family: "JetBrains Mono", monospace; font-size: 11px;
  letter-spacing: 0.1em; text-transform: uppercase;
  margin-right: 10px;
  padding: 3px 8px;
  border: 1px solid rgba(255,255,255,0.08);
  background: rgba(255,255,255,0.03);
  border-radius: 2px;
}}

/* ── Race status banner ── */
.race-banner {{
  display: flex; align-items: center; gap: 12px;
  padding: 10px 18px;
  background: repeating-linear-gradient(45deg,
    rgba(232,0,45,0.18) 0 12px, rgba(232,0,45,0.08) 12px 24px);
  border: 1px solid rgba(232,0,45,0.4);
  font-size: 12px; letter-spacing: 0.1em; text-transform: uppercase;
  margin-bottom: 12px;
}}
.race-banner .tag-sc {{
  background: {COLORS['accent']}; color: #fff; padding: 2px 8px;
  font-weight: 700; font-size: 10px; letter-spacing: 0.18em;
}}
.race-banner.vsc {{
  background: repeating-linear-gradient(45deg,
    rgba(255,242,0,0.12) 0 12px, rgba(255,242,0,0.05) 12px 24px);
  border-color: rgba(255,242,0,0.4);
}}
.race-banner.vsc .tag-sc {{ background: {COLORS['medium']}; color: #000; }}

/* ── Dataframe / table ── */
[data-testid="stDataFrame"] table {{ border-collapse: collapse !important; width: 100%; }}
[data-testid="stDataFrame"] th {{
  background: #141414 !important;
  color: {COLORS['text_2']} !important;
  font-size: 10px !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  font-weight: 600 !important;
  font-family: "JetBrains Mono", monospace !important;
  border-bottom: 1px solid {COLORS['line']} !important;
  padding: 10px 14px !important;
  white-space: nowrap;
  position: sticky; top: 0; z-index: 1;
}}
[data-testid="stDataFrame"] td {{
  font-family: "JetBrains Mono", monospace !important;
  font-size: 12px !important;
  padding: 9px 14px !important;
  border-bottom: 1px solid rgba(42,42,42,0.6) !important;
  color: #dddddd !important;
  transition: background var(--tx-fast);
}}
[data-testid="stDataFrame"] tr:nth-child(even) td {{
  background: rgba(255,255,255,0.015) !important;
}}
[data-testid="stDataFrame"] tr:hover td {{
  background: {COLORS['accent']}08 !important;
}}

/* ── Streamlit alerts → match dark theme ── */
[data-testid="stAlert"] {{
  border-radius: 0 !important;
  border-left-width: 3px !important;
  background: rgba(232,0,45,0.06) !important;
  border-color: {COLORS['accent']}60 !important;
  color: {COLORS['text_2']} !important;
  font-size: 13px !important;
}}
[data-testid="stAlert"][data-baseweb="notification"] > div > div {{
  color: {COLORS['text_2']} !important;
}}

/* ── Spinner ── */
[data-testid="stSpinner"] > div > div {{ border-top-color: {COLORS['accent']} !important; }}

/* ── Shimmer skeleton (utility class for use in markdown) ── */
@keyframes shimmer {{
  0%   {{ background-position: -400px 0; }}
  100% {{ background-position:  400px 0; }}
}}
.skeleton {{
  display: inline-block; border-radius: 2px;
  background: linear-gradient(90deg, {COLORS['surface']} 25%, {COLORS['surface_2']} 50%, {COLORS['surface']} 75%);
  background-size: 400px 100%;
  animation: shimmer 1.4s ease-in-out infinite;
}}

footer, #MainMenu {{ visibility: hidden; }}
</style>
"""

# ─── 3. REUSABLE COMPONENTS ───────────────────────────────────────────────

def kpi_card(label: str, value: str, unit: str = "",
             foot_left: str = "", foot_right: str = "",
             tone: str = "default", sub: str = "", delta: str = ""):
    tone_class = {"default": "", "accent": "accent", "warn": "warn"}.get(tone, "")
    sub_html = f'<span class="sub">{sub}</span>' if sub else ""
    delta_html = ""
    if delta:
        if delta.startswith("+"):
            delta_cls, arrow = "kpi-delta--up", "▲"
        elif delta.startswith("-"):
            delta_cls, arrow = "kpi-delta--down", "▼"
        else:
            delta_cls, arrow = "kpi-delta--neutral", "●"
        delta_html = f'<div style="margin:5px 0 2px;"><span class="kpi-delta {delta_cls}">{arrow} {delta}</span></div>'
    st.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-label"><span>{label}</span><span class="unit">{unit}</span></div>
      <div class="kpi-value {tone_class}">{value}{sub_html}</div>
      {delta_html}
      <div class="kpi-foot"><span>{foot_left}</span><span>{foot_right}</span></div>
    </div>
    """, unsafe_allow_html=True)


def pit_gauge_html(probability: float, color: str = None) -> str:
    """SVG circular donut gauge (adapted from usage-card.tsx CircularGauge)."""
    if color is None:
        color = COLORS["accent"] if probability > 0.5 else COLORS["text_2"]
    pct = max(0.0, min(1.0, probability)) * 100
    circ = 2 * 3.14159265 * 42.5
    filled = (pct / 100) * circ
    return (
        f'<svg aria-hidden="true" fill="none" height="80" width="80" viewBox="0 0 100 100"'
        f' style="transform:rotate(-90deg);display:block;margin:0 auto;">'
        f'<circle cx="50" cy="50" r="42.5" stroke-width="12" stroke-linecap="round"'
        f' style="opacity:.18;stroke:{color};stroke-dasharray:{circ:.1f} {circ:.1f};" />'
        f'<circle cx="50" cy="50" r="42.5" stroke-width="12" stroke-linecap="round"'
        f' style="stroke:{color};transition:stroke-dasharray 300ms;'
        f'stroke-dasharray:{filled:.1f} {circ:.1f};" />'
        f'<text x="50" y="50" text-anchor="middle" dominant-baseline="central"'
        f' style="font-family:\'JetBrains Mono\',monospace;font-size:17px;font-weight:700;'
        f'fill:{color};transform:rotate(90deg);transform-origin:50% 50%;">{pct:.0f}%</text>'
        f'</svg>'
    )


def stat_row_html(stats: list) -> str:
    """3-column (or N-column) stat footer row (adapted from bar-chart-card.tsx footer)."""
    n = len(stats)
    cells = "".join(
        f'<div class="stat-row-cell">'
        f'<div class="stat-row-label">{lbl}</div>'
        f'<div class="stat-row-value">{val}</div>'
        f'</div>'
        for lbl, val in stats
    )
    return f'<div class="stat-row" style="grid-template-columns:repeat({n},1fr);">{cells}</div>'


def compound_badge(compound: str, label: str = None) -> str:
    color = COMPOUND_COLOR.get(compound.upper(), COLORS["text_2"])
    text = label or compound.upper()
    return (
        f'<span class="cbadge">'
        f'<span style="width:10px;height:10px;border-radius:50%;background:{color};'
        f'box-shadow:0 0 6px {color}80;display:inline-block;flex-shrink:0;"></span>'
        f'{text}</span>'
    )


def section_card_open(title: str, subtitle: str = "", right_html: str = ""):
    st.markdown(f"""
    <div class="section-card">
      <div class="section-head">
        <div>
          <div class="section-title">{title}</div>
          <div class="section-sub">{subtitle}</div>
        </div>
        <div>{right_html}</div>
      </div>
    """, unsafe_allow_html=True)


def section_card_close():
    st.markdown("</div>", unsafe_allow_html=True)


def race_banner(kind: str, message: str, right: str = ""):
    vsc_class = "vsc" if kind == "VSC" else ""
    st.markdown(f"""
    <div class="race-banner {vsc_class}">
      <span class="tag-sc">{kind}</span>
      <span>{message}</span>
      <span style="flex:1"></span>
      <span style="font-family:'JetBrains Mono',monospace;color:{COLORS['medium']};">{right}</span>
    </div>
    """, unsafe_allow_html=True)


# ─── 4. PLOTLY THEME ──────────────────────────────────────────────────────
PLOTLY_THEME = {
    "template":      "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor":  "rgba(0,0,0,0)",
    "font":    {"family": "Titillium Web, sans-serif", "color": COLORS["text_2"], "size": 12},
    "margin":  {"l": 50, "r": 20, "t": 20, "b": 40},
    "colorway": [COLORS["accent"], COLORS["medium"], COLORS["hard"],
                 COLORS["inter"], COLORS["wet"], COLORS["text_2"]],
    "xaxis": {
        "gridcolor": COLORS["line"], "zerolinecolor": COLORS["line"],
        "linecolor": COLORS["line"], "tickfont": {"family": "JetBrains Mono", "size": 10},
    },
    "yaxis": {
        "gridcolor": COLORS["line"], "zerolinecolor": COLORS["line"],
        "linecolor": COLORS["line"], "tickfont": {"family": "JetBrains Mono", "size": 10},
    },
    "legend":     {"bgcolor": "rgba(0,0,0,0)", "bordercolor": COLORS["line"]},
    "hoverlabel": {"bgcolor": COLORS["surface_2"], "bordercolor": COLORS["accent"],
                   "font": {"family": "JetBrains Mono", "color": "#fff"}},
}


def apply_theme(fig: go.Figure, height: int = None) -> go.Figure:
    layout = {k: v for k, v in PLOTLY_THEME.items() if k not in ("xaxis", "yaxis")}
    if height:
        layout["height"] = height
    fig.update_layout(**layout)
    fig.update_xaxes(**PLOTLY_THEME["xaxis"])
    fig.update_yaxes(**PLOTLY_THEME["yaxis"])
    return fig


# ─── 5. DATA LOADING ──────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _load_xgb_binary():
    try:
        from src.models.pitstop import load_binary
        return load_binary()
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_xgb_multi():
    try:
        from src.models.pitstop import load_multiclass
        return load_multiclass()
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_bilstm(n_features: int):
    try:
        from src.models.pitstop_lstm import load as load_bilstm
        return load_bilstm(n_features)
    except Exception:
        return None


_FALLBACK_RACES = [
    "Bahrain Grand Prix", "Saudi Arabian Grand Prix", "Australian Grand Prix",
    "Japanese Grand Prix", "Chinese Grand Prix", "Miami Grand Prix",
    "Emilia Romagna Grand Prix", "Monaco Grand Prix", "Canadian Grand Prix",
    "Spanish Grand Prix", "Austrian Grand Prix", "British Grand Prix",
    "Hungarian Grand Prix", "Belgian Grand Prix", "Dutch Grand Prix",
    "Italian Grand Prix", "Azerbaijan Grand Prix", "Singapore Grand Prix",
    "United States Grand Prix", "Mexico City Grand Prix", "São Paulo Grand Prix",
    "Las Vegas Grand Prix", "Qatar Grand Prix", "Abu Dhabi Grand Prix",
]


@st.cache_data(show_spinner=False, ttl=86400)
def _get_race_schedule(year: int) -> list:
    try:
        import fastf1
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        return schedule["EventName"].dropna().tolist()
    except Exception:
        return _FALLBACK_RACES


@st.cache_data(show_spinner=False, ttl=3600)
def load_session_data(year: int, gp: str) -> dict:
    """
    Load race from Parquet cache (fast) or live FastF1 (fallback).
    Returns a dict bundling all DataFrames and derived values.
    """
    # Try Parquet cache first
    try:
        from scripts.precache_races import load_race_fast
        laps = load_race_fast(year, gp)
        # Recover LapTimeSeconds from serialised column if needed
        if "LapTimeSeconds" not in laps.columns:
            for col in laps.columns:
                if "LapTime" in col and col.endswith("Seconds"):
                    laps["LapTimeSeconds"] = laps[col]
                    break
    except Exception:
        from src.data.fetcher import load_session, get_laps, enrich_laps
        session = load_session(year, gp)
        laps = get_laps(session)
        laps["Year"] = year
        laps["EventName"] = gp
        laps = enrich_laps(laps, session, gp)

    kf_df    = fit_kalman_per_stint(laps)
    feat_df  = build_feature_matrix(laps, use_kalman=True)
    deg_df   = fit_degradation_rates(laps)

    compound_median_deg = (
        deg_df.groupby("Compound")["DegRate"].median().to_dict()
        if not deg_df.empty else None
    )
    label_df = add_strategic_labels(feat_df, compound_median_deg)

    drivers     = sorted(laps["Driver"].dropna().unique().tolist())
    total_laps  = int(laps["LapNumber"].max()) if not laps.empty else 0
    sc_active   = bool(laps.get("SafetyCar", pd.Series(0)).sum() > 0)
    vsc_active  = bool(laps.get("VSC",       pd.Series(0)).sum() > 0)

    return {
        "laps":       laps,
        "kf_df":      kf_df,
        "feat_df":    feat_df,
        "deg_df":     deg_df,
        "label_df":   label_df,
        "drivers":    drivers,
        "total_laps": total_laps,
        "sc_active":  sc_active,
        "vsc_active": vsc_active,
    }


# ─── 6. CHART BUILDERS ────────────────────────────────────────────────────

def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

def build_degradation_scatter(data: dict, driver: str) -> go.Figure:
    laps = data["kf_df"].copy()
    laps = ensure_lap_time_seconds(laps)
    tyre_col = "TyreLife" if "TyreLife" in laps.columns else "TyreAge"
    laps = laps.dropna(subset=["LapTimeSeconds", tyre_col, "Compound"])

    fig = go.Figure()

    if driver == "All":
        # Field-wide view: median line + IQR band per compound
        for compound, color in COMPOUND_COLOR.items():
            sub = laps[laps["Compound"] == compound]
            if len(sub) < 5:
                continue
            sub = sub.copy()
            sub["AgeBin"] = sub[tyre_col].astype(int)
            grp = sub.groupby("AgeBin")["LapTimeSeconds"]
            stats = pd.DataFrame({
                "median": grp.median(),
                "q25":    grp.quantile(0.25),
                "q75":    grp.quantile(0.75),
                "count":  grp.count(),
            }).reset_index().rename(columns={"AgeBin": "age"})
            stats = stats[stats["count"] >= 3].sort_values("age")
            if stats.empty:
                continue

            rgba = _hex_to_rgba(color, 0.13)
            # IQR band
            fig.add_trace(go.Scatter(
                x=pd.concat([stats["age"], stats["age"].iloc[::-1]]),
                y=pd.concat([stats["q75"], stats["q25"].iloc[::-1]]),
                fill="toself", fillcolor=rgba,
                line=dict(width=0), showlegend=False, hoverinfo="skip",
            ))
            # Median line
            fig.add_trace(go.Scatter(
                x=stats["age"], y=stats["median"],
                mode="lines+markers", name=compound,
                line=dict(color=color, width=2.5),
                marker=dict(size=5, color=color),
                hovertemplate=(
                    f"<b>{compound}</b><br>"
                    "Age: %{x} laps<br>"
                    "Median: %{y:.3f}s<br>"
                    "n=%{customdata}<extra></extra>"
                ),
                customdata=stats["count"].values,
            ))
    else:
        # Single driver: scatter + Kalman trend line
        drv_laps = laps[laps["Driver"] == driver]
        for compound, color in COMPOUND_COLOR.items():
            sub = drv_laps[drv_laps["Compound"] == compound]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub[tyre_col], y=sub["LapTimeSeconds"],
                mode="markers", name=compound,
                marker=dict(color=color, size=6, opacity=0.85),
                hovertemplate=(
                    f"<b>{driver}</b> L%{{customdata}}<br>"
                    "Age: %{x}  Time: %{y:.3f}s<extra></extra>"
                ),
                customdata=sub["LapNumber"].values,
            ))
            if "KF_BasePace" in sub.columns and "KF_DegRate" in sub.columns:
                sub_s = sub.sort_values(tyre_col)
                tx = sub_s[tyre_col].values
                ty = sub_s["KF_BasePace"].values + sub_s["KF_DegRate"].values * tx
                fig.add_trace(go.Scatter(
                    x=tx, y=ty, mode="lines",
                    name=f"{compound} trend",
                    line=dict(color=color, width=1.5, dash="dot"),
                    showlegend=False,
                ))
        # Cliff markers
        if "KF_DegCliff" in drv_laps.columns:
            cliff = drv_laps[drv_laps["KF_DegCliff"] == 1]
            if not cliff.empty:
                fig.add_trace(go.Scatter(
                    x=cliff[tyre_col], y=cliff["LapTimeSeconds"],
                    mode="markers", name="Deg cliff",
                    marker=dict(symbol="x", size=11, color="orange",
                                line=dict(width=2, color="orange")),
                ))

    fig.update_layout(xaxis_title="Tyre age (laps)", yaxis_title="Lap time (s)")
    return apply_theme(fig, height=420)


def build_kf_rate_chart(data: dict, driver: str) -> go.Figure:
    kf = data["kf_df"].copy().dropna(subset=["KF_DegRate"]).sort_values("LapNumber")

    fig = go.Figure()

    if driver == "All":
        # Per-compound mean ± 1σ ribbon across all drivers
        for compound, color in COMPOUND_COLOR.items():
            sub = kf[kf["Compound"] == compound]
            if len(sub) < 3:
                continue
            grp = sub.groupby("LapNumber")["KF_DegRate"]
            stats = pd.DataFrame({
                "mean":  grp.mean(),
                "std":   grp.std().fillna(0),
                "count": grp.count(),
            }).reset_index()
            stats = stats[stats["count"] >= 2].sort_values("LapNumber")
            if stats.empty:
                continue
            stats["upper"] = stats["mean"] + stats["std"]
            stats["lower"] = stats["mean"] - stats["std"]

            rgba = _hex_to_rgba(color, 0.13)
            fig.add_trace(go.Scatter(
                x=pd.concat([stats["LapNumber"], stats["LapNumber"].iloc[::-1]]),
                y=pd.concat([stats["upper"], stats["lower"].iloc[::-1]]),
                fill="toself", fillcolor=rgba,
                line=dict(width=0), showlegend=False, hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=stats["LapNumber"], y=stats["mean"],
                mode="lines", name=compound,
                line=dict(color=color, width=2.5),
                hovertemplate=(
                    f"<b>{compound}</b> L%{{x}}<br>"
                    "Mean: %{y:.3f} s/lap<extra></extra>"
                ),
            ))
    else:
        # Single driver: faded raw dots + 5-lap centred rolling mean
        drv_kf = kf[kf["Driver"] == driver]
        for compound, color in COMPOUND_COLOR.items():
            sub = drv_kf[drv_kf["Compound"] == compound].sort_values("LapNumber")
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["LapNumber"], y=sub["KF_DegRate"],
                mode="markers", name=f"{compound}",
                marker=dict(color=color, size=4, opacity=0.35),
                showlegend=False, hoverinfo="skip",
            ))
            smoothed = sub["KF_DegRate"].rolling(5, min_periods=1, center=True).mean()
            fig.add_trace(go.Scatter(
                x=sub["LapNumber"], y=smoothed,
                mode="lines", name=compound,
                line=dict(color=color, width=2),
                hovertemplate=(
                    f"<b>{compound}</b> L%{{x}}<br>"
                    "Deg rate: %{y:.3f} s/lap<extra></extra>"
                ),
            ))

    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["line"], line_width=1)
    fig.add_hline(
        y=KF_CLIFF_THRESHOLD, line_dash="dash",
        line_color="orange", line_width=1,
        annotation_text=f"cliff  {KF_CLIFF_THRESHOLD}",
        annotation_font_color="orange",
        annotation_position="top right",
    )
    fig.update_layout(xaxis_title="Lap", yaxis_title="Kalman deg rate (s/lap)")
    return apply_theme(fig, height=320)


def build_pit_probability_bars(data: dict, feat_view: pd.DataFrame,
                                model_key: str, alpha: float) -> tuple[go.Figure, dict]:
    X, _, feature_cols = prepare_X_y(feat_view)

    from src.models.pitstop import predict_with_uncertainty

    if model_key == "XGB · Binary":
        model = _load_xgb_binary()
        if model is None:
            return go.Figure(), {}
        r = predict_with_uncertainty(model, X, alpha=1 - alpha)
        probs = r["probs"][:, 1]
        confidence = r["confidence"]
    elif model_key == "XGB · Compound":
        model = _load_xgb_multi()
        if model is None:
            return go.Figure(), {}
        n_model_feats = getattr(model, "n_features_in_", None)
        if n_model_feats is not None and X.shape[1] != n_model_feats:
            raise ValueError(
                f"Feature mismatch: model expects {n_model_feats} features, "
                f"got {X.shape[1]} from current session. "
                f"Retrain with: python src/models/pitstop.py"
            )
        r = predict_with_uncertainty(model, X, alpha=1 - alpha, mode="multiclass")
        probs = r["probs"][:, 1:].max(axis=1)
        confidence = r["confidence"]
    else:
        model = _load_bilstm(len(feature_cols))
        if model is None:
            return go.Figure(), {}
        import torch
        from src.models.pitstop_lstm import LapSequenceDataset
        dataset = LapSequenceDataset(feat_view, feature_cols)
        loader = torch.utils.data.DataLoader(dataset, batch_size=512)
        model.eval()
        raw = []
        with torch.no_grad():
            for Xb, _ in loader:
                raw.extend(torch.sigmoid(model(Xb)).numpy())
        probs = np.array(raw)
        confidence = np.abs(probs - 0.5) * 2
        feat_view = feat_view.iloc[-len(probs):].copy()
        r = {"threshold": 0.5}

    # Align feat_view to match the number of predictions (models may produce
    # fewer outputs than input rows if feature sets differ from training time).
    if len(probs) != len(feat_view):
        feat_view = feat_view.iloc[-len(probs):].copy()

    prob_df = feat_view[["Driver", "LapNumber", "Compound"]].copy()
    prob_df["P"] = probs
    prob_df["Conf"] = confidence
    prob_df["WillPitInN"] = feat_view.get("WillPitInN", pd.Series(0, index=feat_view.index)).values

    actual_pits = prob_df[prob_df["WillPitInN"] == 1]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=prob_df["LapNumber"], y=prob_df["P"],
        marker_color=[COMPOUND_COLOR.get(c, "#888") for c in prob_df["Compound"]],
        name="P(pit)",
        error_y=dict(
            type="data",
            array=((1 - prob_df["Conf"]) * 0.12).values,
            visible=True,
            color="rgba(200,200,200,0.35)",
        ),
    ))
    if not actual_pits.empty:
        fig.add_trace(go.Scatter(
            x=actual_pits["LapNumber"], y=[1.06] * len(actual_pits),
            mode="markers", name="Actual pit window",
            marker=dict(symbol="triangle-down", size=11, color="white"),
        ))
    threshold = alpha
    fig.add_hline(y=threshold, line_dash="dash", line_color=COLORS["line"],
                  annotation_text=f"{threshold:.0%} threshold",
                  annotation_font_color=COLORS["text_2"])
    fig.update_layout(xaxis_title="Lap", yaxis_title="P(pit ≤ 3L)", yaxis_range=[0, 1.15])
    return apply_theme(fig, height=370), {"prob_df": prob_df, "r": r, "probs": probs}


def build_strategy_gantt(data: dict, show_windows: bool) -> go.Figure:
    laps = data["laps"]
    stints = (
        laps.groupby(["Driver", "Stint", "Compound"])
        .agg(StartLap=("LapNumber", "min"), EndLap=("LapNumber", "max"))
        .reset_index()
    )
    max_lap = int(laps["LapNumber"].max())

    # Compute bar width as the gap to the next stint's start so bars tile
    # perfectly — no seams even when pit laps are absent from both stints.
    stints = stints.sort_values(["Driver", "StartLap"]).copy()
    stints["NextStart"] = (
        stints.groupby("Driver")["StartLap"].shift(-1).fillna(max_lap + 1)
    )
    stints["BarWidth"] = stints["NextStart"] - stints["StartLap"]

    # Sort drivers by final position (best at top); fall back to alphabetical
    if "Position" in laps.columns:
        final_pos = (
            laps.sort_values("LapNumber")
            .groupby("Driver")["Position"]
            .last()
            .sort_values()
        )
        drivers_order = final_pos.index.tolist()[::-1]
    else:
        drivers_order = sorted(stints["Driver"].unique().tolist(), reverse=True)

    fig = go.Figure()

    for compound, color in COMPOUND_COLOR.items():
        sub = stints[stints["Compound"] == compound]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            name=compound,
            x=sub["BarWidth"],
            y=sub["Driver"],
            base=sub["StartLap"] - 1,
            orientation="h",
            marker=dict(color=color, opacity=0.90, line=dict(width=0)),
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"{compound}<br>"
                "L%{base:.0f} → L%{customdata[0]:.0f}"
                " · %{customdata[1]:.0f} laps<extra></extra>"
            ),
            customdata=sub[["EndLap", "BarWidth"]].values,
        ))

    # Pit stop markers — small vertical tick on driver row
    if "PitInTime" in laps.columns:
        pit_laps = (
            laps[laps["PitInTime"].notna()][["Driver", "LapNumber"]]
            .drop_duplicates()
        )
        if not pit_laps.empty:
            fig.add_trace(go.Scatter(
                x=pit_laps["LapNumber"],
                y=pit_laps["Driver"],
                mode="markers",
                name="Pit stop",
                marker=dict(
                    symbol="line-ns",
                    size=16,
                    color=COLORS["accent"],
                    line=dict(width=2, color=COLORS["accent"]),
                ),
                hovertemplate="<b>%{y}</b> pit L%{x}<extra></extra>",
            ))

    height = max(420, len(drivers_order) * 26)

    fig.update_layout(
        barmode="overlay",
        xaxis=dict(
            title="Lap",
            range=[0, max_lap + 1],
            tickmode="linear", tick0=0, dtick=5,
        ),
        yaxis=dict(
            title="",
            categoryorder="array",
            categoryarray=drivers_order,
        ),
        showlegend=True,
        bargap=0.18,
    )
    return apply_theme(fig, height=height)


def build_compound_stacked_bars(data: dict, feat_view: pd.DataFrame, alpha: float) -> go.Figure:
    model = _load_xgb_multi()
    if model is None or feat_view.empty:
        return apply_theme(go.Figure(), height=320)

    from src.models.pitstop import predict_with_uncertainty
    X, _, _ = prepare_X_y_multiclass(feat_view)
    r = predict_with_uncertainty(model, X, alpha=1 - alpha, mode="multiclass")

    rec_df = feat_view[["LapNumber"]].copy()
    rec_df["P_NoPit"]  = r["probs"][:, 0]
    rec_df["P_SOFT"]   = r["probs"][:, 1]
    rec_df["P_MEDIUM"] = r["probs"][:, 2]
    rec_df["P_HARD"]   = r["probs"][:, 3]
    pit_likely = rec_df[rec_df["P_NoPit"] < 0.5]

    fig = go.Figure()
    for compound, col, color in [
        ("SOFT",   "P_SOFT",   COLORS["soft"]),
        ("MEDIUM", "P_MEDIUM", COLORS["medium"]),
        ("HARD",   "P_HARD",   COLORS["hard"]),
    ]:
        fig.add_trace(go.Bar(
            name=compound, x=pit_likely["LapNumber"], y=pit_likely[col],
            marker_color=color,
        ))
    fig.update_layout(barmode="stack", xaxis_title="Candidate lap", yaxis_title="P(compound)")
    return apply_theme(fig, height=320)


def build_stint_forecast(data: dict) -> go.Figure:
    """
    Estimate remaining laps before the tyre cliff per compound,
    using the Kalman deg rate trajectory.
    """
    kf = data["kf_df"].dropna(subset=["KF_DegRate", "Compound"])
    if kf.empty:
        return apply_theme(go.Figure(), height=320)

    CLIFF_THRESHOLD = 0.08  # s/lap jump that signals cliff
    records = []
    for (compound,), group in kf.groupby(["Compound"]):
        group = group.sort_values("TyreLife" if "TyreLife" in group.columns else "LapNumber")
        rates = group["KF_DegRate"].values
        # Find where rate exceeds median+cliff_threshold
        median_rate = np.median(rates)
        cliff_idx = np.where(rates > median_rate + CLIFF_THRESHOLD)[0]
        cliff_lap = int(cliff_idx[0]) if len(cliff_idx) > 0 else len(rates)
        records.append({"Compound": compound, "CliffLap": cliff_lap,
                        "AvgRate": float(median_rate), "Samples": len(group)})

    df = pd.DataFrame(records)
    if df.empty:
        return apply_theme(go.Figure(), height=320)

    colors = [COMPOUND_COLOR.get(c, "#888") for c in df["Compound"]]
    fig = go.Figure(go.Bar(
        x=df["Compound"], y=df["CliffLap"],
        marker_color=colors,
        text=df["CliffLap"].astype(str) + " laps",
        textposition="outside",
        textfont=dict(family="JetBrains Mono", color=COLORS["text_2"]),
    ))
    fig.update_layout(yaxis_title="Laps before cliff", xaxis_title="Compound")
    return apply_theme(fig, height=320)


def _stratified_shap_sample(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return a stratified sample of X balanced across pit/no-pit labels."""
    if len(X) <= SHAP_SAMPLE_SIZE:
        return X
    rng = np.random.default_rng(42)
    pit_idx = np.where(y == 1)[0]
    nopit_idx = np.where(y == 0)[0]
    n_pit = min(len(pit_idx), SHAP_SAMPLE_SIZE // 2)
    n_nopit = min(len(nopit_idx), SHAP_SAMPLE_SIZE - n_pit)
    idx = np.concatenate([
        rng.choice(pit_idx, n_pit, replace=False),
        rng.choice(nopit_idx, n_nopit, replace=False),
    ])
    return X[idx]


def build_shap_bars(data: dict, feat_view: pd.DataFrame, scope: str = "global") -> go.Figure:
    model = _load_xgb_binary()
    if model is None or feat_view.empty:
        return apply_theme(go.Figure(), height=360)

    X, y, feature_cols = prepare_X_y(feat_view)
    sample = _stratified_shap_sample(X, y)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(sample)

    if scope == "global":
        mean_abs = np.abs(shap_vals).mean(axis=0)
        order = np.argsort(mean_abs)[-12:]
        fig = go.Figure(go.Bar(
            x=mean_abs[order],
            y=[feature_cols[i] for i in order],
            orientation="h",
            marker_color=COLORS["accent"],
        ))
        fig.update_layout(xaxis_title="Mean |SHAP|", yaxis_title="")
    else:
        # Last lap signed SHAP values
        last_shap = shap_vals[-1]
        order = np.argsort(np.abs(last_shap))[-12:]
        colors = [COLORS["accent"] if v > 0 else COLORS["inter"] for v in last_shap[order]]
        fig = go.Figure(go.Bar(
            x=last_shap[order],
            y=[feature_cols[i] for i in order],
            orientation="h",
            marker_color=colors,
        ))
        fig.add_vline(x=0, line_color=COLORS["line"])
        fig.update_layout(xaxis_title="SHAP value (red=→PIT, green=→STAY)", yaxis_title="")

    return apply_theme(fig, height=360)


# ─── 7. SIDEBAR ───────────────────────────────────────────────────────────

def render_sidebar(xgb_binary, xgb_multi) -> dict:
    with st.sidebar:
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:10px;padding-bottom:18px;
                    border-bottom:1px solid {COLORS['line']};margin-bottom:20px;">
          <div style="width:34px;height:34px;background:{COLORS['accent']};
                      clip-path:polygon(0 0,100% 0,80% 100%,0 100%);
                      box-shadow:4px 0 0 {COLORS['accent_hot']};flex-shrink:0;"></div>
          <div>
            <div style="font-weight:900;font-size:19px;letter-spacing:0.02em;">
              Faast<span style="color:{COLORS['accent']}">F1</span>
            </div>
            <div style="font-size:9.5px;letter-spacing:0.22em;color:{COLORS['text_2']};
                        text-transform:uppercase;">Strategy Terminal · 2.5</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**SESSION**")
        season = st.selectbox("Season", list(range(2018, 2026)), index=6,
                              label_visibility="collapsed")
        race_list = _get_race_schedule(season)
        default_idx = race_list.index("Bahrain Grand Prix") if "Bahrain Grand Prix" in race_list else 0
        gp = st.selectbox("Grand Prix", race_list, index=default_idx,
                          label_visibility="collapsed")

        st.markdown("**DRIVER**")
        # Populated dynamically after load; placeholder until then
        drivers_loaded = st.session_state.get("drivers") or []
        driver_opts = ["All"] + drivers_loaded
        driver = st.selectbox("Driver", driver_opts, label_visibility="collapsed")

        st.markdown("**MODEL**")
        model_key = st.radio(
            "Model", ["XGB · Binary", "XGB · Compound", "BiLSTM"],
            horizontal=True, label_visibility="collapsed",
        )

        st.markdown("**CONFIDENCE**")
        conf = st.slider("Confidence", 80, 99, 90, label_visibility="collapsed") / 100

        st.markdown("**FILTERS**")
        exclude_sc   = st.toggle("Exclude SC / VSC pits", value=True)
        show_windows = st.toggle("Show predicted windows", value=True)

        load = st.button("▸  LOAD SESSION")

        # Sidebar footer with real model info
        f1_score  = "–"
        n_feats   = len(get_feature_columns())
        cache_hit = "–"
        if xgb_binary is not None:
            f1_score = "trained"
        if st.session_state.get("last_load_source"):
            cache_hit = st.session_state["last_load_source"]

        st.markdown(f"""
        <div style="margin-top:28px;padding-top:16px;border-top:1px solid {COLORS['line']};
                    font-size:10.5px;color:{COLORS['text_3']};line-height:1.7;
                    font-family:'JetBrains Mono',monospace;">
          <div style="display:flex;justify-content:space-between;">
            <span>FastF1</span><span>cache</span></div>
          <div style="display:flex;justify-content:space-between;">
            <span>Features</span><span>{n_feats}</span></div>
          <div style="display:flex;justify-content:space-between;">
            <span>XGB Binary</span>
            <span style="color:{'#39B54A' if xgb_binary else COLORS['accent']};">
              {'✓ loaded' if xgb_binary else '✗ not trained'}</span></div>
          <div style="display:flex;justify-content:space-between;">
            <span>XGB Compound</span>
            <span style="color:{'#39B54A' if xgb_multi else COLORS['accent']};">
              {'✓ loaded' if xgb_multi else '✗ not trained'}</span></div>
        </div>
        """, unsafe_allow_html=True)

    return {
        "season": season, "gp": gp, "driver": driver,
        "model": model_key, "confidence": conf,
        "exclude_sc": exclude_sc, "show_windows": show_windows,
        "load": load,
    }


# ─── 8. TAB RENDERERS ─────────────────────────────────────────────────────

def _laps_to_cliff(data: dict, driver: str) -> str | None:
    """Estimate laps remaining before the tyre hits its degradation cliff.

    Uses the Kalman-filtered deg rate trend for the current driver's last
    stint. Returns a string like "8", "~4", "NOW", or None when insufficient
    data is available.
    """
    kf = data["kf_df"].copy()
    if driver != "All":
        kf = kf[kf["Driver"] == driver]
    kf = kf.dropna(subset=["KF_DegRate"])
    if kf.empty or "Stint" not in kf.columns:
        return None

    last_stint = kf["Stint"].max()
    stint_kf = kf[kf["Stint"] == last_stint].sort_values("LapNumber")
    rates = stint_kf["KF_DegRate"].dropna().values
    if len(rates) < 3:
        return None

    median_rate = np.median(rates)
    threshold = median_rate + KF_CLIFF_THRESHOLD
    current_rate = rates[-1]

    # Already past the cliff
    if current_rate >= threshold:
        return "NOW"

    # Cliff already occurred somewhere in this stint
    cliff_indices = np.where(rates > threshold)[0]
    if len(cliff_indices) > 0:
        laps_remaining = cliff_indices[0] - (len(rates) - 1)
        return str(max(0, laps_remaining))

    # No cliff yet — extrapolate from the recent trend in rate
    window = rates[-min(5, len(rates)):]
    trend = float(np.polyfit(np.arange(len(window)), window, 1)[0])
    if trend <= 0:
        return ">20"
    est = int((threshold - current_rate) / trend)
    return f"~{max(0, est)}"


def tab_degradation(state: dict, data: dict, feat_view: pd.DataFrame):
    driver = state["driver"]

    # KPIs from real data
    kf = data["kf_df"]
    kf_drv = kf[kf["Driver"] == driver] if driver != "All" else kf
    kf_rate_col = "KF_DegRate"

    rates_series   = kf_drv[kf_rate_col].dropna()
    last_rate      = float(rates_series.iloc[-1]) if not rates_series.empty else None
    prev_rate      = float(rates_series.iloc[-2]) if len(rates_series) >= 2 else None
    last_compound  = kf_drv["Compound"].dropna().iloc[-1] if not kf_drv.empty else "–"
    last_stint     = int(kf_drv["Stint"].dropna().iloc[-1]) if not kf_drv.empty else "–"
    best_lap       = kf_drv["LapTimeSeconds"].min() if "LapTimeSeconds" in kf_drv.columns else None

    # Deg rate delta badge (higher rate = worse = down for performance)
    rate_delta_str = ""
    if last_rate is not None and prev_rate is not None:
        diff = last_rate - prev_rate
        rate_delta_str = f"{diff:+.3f}"

    # Pace delta vs field median
    field_median = data["kf_df"]["LapTimeSeconds"].median() if "LapTimeSeconds" in data["kf_df"].columns else None
    pace_delta   = (kf_drv["LapTimeSeconds"].iloc[-5:].mean() - field_median) if (field_median is not None and not kf_drv.empty) else None
    pace_delta_str = f"{pace_delta:+.2f}" if pace_delta is not None else ""

    laps_cliff = _laps_to_cliff(data, driver)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Current Deg Rate",
                 f"{last_rate:.3f}" if last_rate is not None else "–",
                 unit="s/lap",
                 foot_left=f"Stint {last_stint} · {last_compound}",
                 foot_right="Kalman filtered",
                 delta=rate_delta_str)
    with c2:
        cliff_label = laps_cliff if laps_cliff is not None else "–"
        cliff_tone = "accent" if laps_cliff is not None and str(laps_cliff).lstrip("~") in ("0", "1", "2") else "warn"
        kpi_card("Laps to Cliff", str(cliff_label), unit="laps", tone=cliff_tone,
                 foot_left="Kalman extrapolation", foot_right=f"KF threshold {KF_CLIFF_THRESHOLD}")
    with c3:
        kpi_card("Stint Best",
                 _fmt_lap(best_lap) if best_lap else "–",
                 unit="lap time",
                 foot_left=f"{driver}" if driver != "All" else "field best",
                 foot_right="")
    with c4:
        kpi_card("Pace Δ Field",
                 f"{pace_delta:+.2f}" if pace_delta is not None else "–",
                 unit="median Δ",
                 tone="accent" if pace_delta and pace_delta > 0 else "default",
                 foot_left="Rolling 5 laps", foot_right="",
                 delta=pace_delta_str)

    legend = compound_badge("SOFT") + compound_badge("MEDIUM") + compound_badge("HARD")
    deg_sub = (
        "Field median ± IQR band per compound · hover for lap count"
        if driver == "All" else
        "Scatter + Kalman smoothed trend · per compound · ✕ = cliff detected"
    )
    section_card_open("Lap time vs. Tyre Age", deg_sub, right_html=legend)
    try:
        fig = build_degradation_scatter(data, driver)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    except Exception as e:
        st.warning(f"Chart error: {e}")
    section_card_close()

    kf_sub = (
        "Mean ± 1σ ribbon per compound across field · — = cliff threshold"
        if driver == "All" else
        "Smoothed deg rate (5-lap rolling) · faint dots = raw values · — = cliff threshold"
    )
    section_card_open("Kalman Filter — Live Degradation Rate", kf_sub)
    try:
        fig2 = build_kf_rate_chart(data, driver)
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
    except Exception as e:
        st.warning(f"Chart error: {e}")
    section_card_close()

    section_card_open("Compound Summary", "Linear regression degradation rates across field")
    try:
        deg_df = data["deg_df"]
        if not deg_df.empty:
            st.dataframe(
                get_compound_deg_summary(deg_df)
                .style.format({"AvgDegRate": "{:.3f}", "MedDegRate": "{:.3f}", "StdDegRate": "{:.3f}"}),
                use_container_width=True,
            )
    except Exception as e:
        st.warning(f"Table error: {e}")
    section_card_close()


def tab_pit_probability(state: dict, data: dict, feat_view: pd.DataFrame):
    model_key  = state["model"]
    alpha      = state["confidence"]

    c1, c2, c3, c4 = st.columns(4)

    try:
        fig, meta = build_pit_probability_bars(data, feat_view, model_key, alpha)
        prob_df   = meta.get("prob_df", pd.DataFrame())
        r         = meta.get("r", {})
        probs     = meta.get("probs", np.array([]))

        last_p    = float(probs[-1]) if len(probs) > 0 else 0.0
        prev_p    = float(probs[-2]) if len(probs) > 1 else last_p
        peak_p    = float(probs.max()) if len(probs) > 0 else 0.0
        peak_lap  = int(prob_df.loc[prob_df["P"].idxmax(), "LapNumber"]) if not prob_df.empty else 0
        avg_conf  = float(prob_df["Conf"].mean()) if not prob_df.empty else 0.0
        threshold = r.get("threshold", alpha)

        prob_delta_str = f"{(last_p - prev_p):+.0%}" if len(probs) > 1 else ""
        gauge_color = COLORS["accent"] if last_p > alpha else COLORS["text_3"]

        with c1: kpi_card("Pit Prob Now", f"{last_p:.0%}", unit="next 3L",
                          tone="accent" if last_p > alpha else "default",
                          foot_left=f"Threshold {alpha:.0%}", foot_right="",
                          delta=prob_delta_str)
        with c2: kpi_card("Peak P in window", f"{peak_p:.0%}", unit=f"L{peak_lap}",
                          foot_left=model_key, foot_right="")
        with c3: kpi_card("Avg Confidence", f"{avg_conf:.2f}", unit="margin",
                          foot_left="Top-1 − Top-2 prob", foot_right="")
        with c4: kpi_card("Conformal τ", f"{threshold:.3f}", unit=f"{alpha:.0%} cover",
                          foot_left="Cal set threshold", foot_right="")

        # Gauge + probability bars side by side
        col_gauge, col_chart = st.columns([1, 3])
        with col_gauge:
            section_card_open("Current Lap", f"P(pit) gauge · last lap")
            st.markdown(
                f'<div style="padding:10px 0 6px;">{pit_gauge_html(last_p, gauge_color)}</div>'
                + stat_row_html([
                    ("Prob", f"{last_p:.0%}"),
                    ("Peak", f"{peak_p:.0%}"),
                    ("Conf", f"{avg_conf:.2f}"),
                ]),
                unsafe_allow_html=True,
            )
            section_card_close()
        with col_chart:
            section_card_open("Per-Lap Pit Probability",
                              f"P(pit ≤ 3L) · {model_key} · ▼ = actual pit window · — = {alpha:.0%} threshold")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            section_card_close()

    except Exception as e:
        with c1: kpi_card("Pit Prob Now", "–", unit="next 3L")
        with c2: kpi_card("Peak P", "–", unit="")
        with c3: kpi_card("Avg Confidence", "–", unit="")
        with c4: kpi_card("Conformal τ", "–", unit="")
        st.warning(f"Model not available: {e}. Train with `python src/models/pitstop.py`")


def tab_strategy_timeline(state: dict, data: dict, feat_view: pd.DataFrame):
    laps     = data["laps"]
    label_df = data["label_df"]

    total_pits = int(laps["PitInTime"].notna().sum()) if "PitInTime" in laps.columns else 0
    sc_laps    = int(laps.get("SafetyCar", pd.Series(0)).sum())
    vsc_laps   = int(laps.get("VSC", pd.Series(0)).sum())
    stints_n   = laps.groupby(["Driver", "Stint"]).ngroups if "Stint" in laps.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Total Pits", str(total_pits), unit="this race",
                      foot_left="across field", foot_right="")
    with c2: kpi_card("SC Laps", str(sc_laps), unit="safety car",
                      tone="accent" if sc_laps > 0 else "default",
                      foot_left=f"VSC laps: {vsc_laps}", foot_right="")
    with c3: kpi_card("Total Stints", str(stints_n), unit="field",
                      foot_left="all drivers", foot_right="")
    with c4:
        if label_df is not None and "UndercutLap" in label_df.columns:
            kpi_card("Undercuts", str(int(label_df["UndercutLap"].sum())),
                     unit="detected", foot_left="gap < 2.5s", foot_right="")
        else:
            kpi_card("Undercuts", "–", unit="detected")

    legend = compound_badge("SOFT") + compound_badge("MEDIUM") + compound_badge("HARD")
    section_card_open("Strategy Timeline · Full Field",
                      "Stints per driver · colored by compound · | = actual pit stop",
                      right_html=legend)
    try:
        fig3 = build_strategy_gantt(data, state["show_windows"])
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})
    except Exception as e:
        st.warning(f"Chart error: {e}")
    section_card_close()

    if label_df is not None and "UndercutLap" in label_df.columns:
        uc = label_df[label_df["UndercutLap"] == 1][
            ["Driver", "LapNumber", "Compound", "GapAhead", "TyreAge"]
        ].sort_values("LapNumber").head(20)
        if not uc.empty:
            section_card_open("Undercut Opportunities", "Gap ahead < 2.5s on laps leading to a pit")
            st.dataframe(
                uc.style.format({"GapAhead": "{:.2f}", "TyreAge": "{:.0f}"}),
                use_container_width=True,
            )
            section_card_close()


def tab_compound_rec(state: dict, data: dict, feat_view: pd.DataFrame):
    model = _load_xgb_multi()
    alpha = state["confidence"]

    if model is None:
        st.warning("Multiclass model not trained. Run: `python src/models/pitstop.py`")
        return

    from src.models.pitstop import predict_with_uncertainty
    X, _, _ = prepare_X_y_multiclass(feat_view)
    r = predict_with_uncertainty(model, X, alpha=1 - alpha, mode="multiclass")

    last_class = int(r["pred_class"][-1]) if len(r["pred_class"]) > 0 else 0
    last_conf  = float(r["confidence"][-1]) if len(r["confidence"]) > 0 else 0.0
    probs_last = r["probs"][-1] if len(r["probs"]) > 0 else [0, 0, 0, 0]

    # Second choice
    probs_copy = probs_last.copy()
    probs_copy[last_class] = 0
    second_class = int(np.argmax(probs_copy))
    delta_to_primary = float(probs_last[last_class] - probs_last[second_class])

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Recommended", COMPOUND_NAMES.get(last_class, "–"),
                      unit="next stint", tone="warn" if last_class == 2 else "default",
                      foot_left="XGB · Compound", foot_right=f"p = {probs_last[last_class]:.2f}")
    with c2: kpi_card("2nd Choice", COMPOUND_NAMES.get(second_class, "–"),
                      unit="runner-up", tone="default",
                      foot_left="Δ to primary", foot_right=f"−{delta_to_primary:.2f}")
    with c3: kpi_card("Confidence", f"{last_conf:.2f}", unit="margin",
                      foot_left="top-1 − top-2", foot_right="")
    with c4: kpi_card("Coverage", f"{alpha:.0%}", unit="conformal",
                      foot_left="prediction set", foot_right="")

    # Compound probability stat row for last lap
    p_nopit  = float(probs_last[0]) if len(probs_last) > 0 else 0.0
    p_soft   = float(probs_last[1]) if len(probs_last) > 1 else 0.0
    p_medium = float(probs_last[2]) if len(probs_last) > 2 else 0.0
    p_hard   = float(probs_last[3]) if len(probs_last) > 3 else 0.0
    st.markdown(
        stat_row_html([
            ("No Pit",  f"{p_nopit:.0%}"),
            ("Soft",    f"{p_soft:.0%}"),
            ("Medium",  f"{p_medium:.0%}"),
            ("Hard",    f"{p_hard:.0%}"),
            ("Primary", f"{probs_last[last_class]:.0%}"),
        ]),
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        section_card_open("Probability by compound", "XGBoost · per candidate lap")
        try:
            fig4 = build_compound_stacked_bars(data, feat_view, alpha)
            st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})
        except Exception as e:
            st.warning(f"Chart error: {e}")
        section_card_close()
    with col_b:
        section_card_open("Stint length forecast", "Expected laps before cliff · per compound")
        try:
            fig5 = build_stint_forecast(data)
            st.plotly_chart(fig5, use_container_width=True, config={"displayModeBar": False})
        except Exception as e:
            st.warning(f"Chart error: {e}")
        section_card_close()


def tab_shap(state: dict, data: dict, feat_view: pd.DataFrame):
    model = _load_xgb_binary()
    if model is None:
        st.warning("XGBoost binary model not trained. Run: `python src/models/pitstop.py`")
        return

    from src.models.pitstop import predict_with_uncertainty
    X, y, feature_cols = prepare_X_y(feat_view)
    r = predict_with_uncertainty(model, X, alpha=1 - state["confidence"])

    last_p   = float(r["probs"][-1, 1]) if len(r["probs"]) > 0 else 0.0
    base_rate = float((feat_view.get("WillPitInN", pd.Series(0)) == 1).mean())

    with st.spinner("Computing SHAP values…"):
        sample = _stratified_shap_sample(X, y)
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(sample)

    top_feat_idx  = int(np.argmax(np.abs(shap_vals).mean(axis=0)))
    top_feat_name = feature_cols[top_feat_idx] if top_feat_idx < len(feature_cols) else "–"
    top_feat_val  = float(np.abs(shap_vals).mean(axis=0)[top_feat_idx])

    # Counter feature (most negative mean SHAP)
    counter_idx  = int(np.argmin(shap_vals.mean(axis=0)))
    counter_name = feature_cols[counter_idx] if counter_idx < len(feature_cols) else "–"
    counter_val  = float(shap_vals.mean(axis=0)[counter_idx])

    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi_card("Prediction", f"{last_p:.2f}", unit="pit ≤ 3L", tone="accent",
                      foot_left="Base rate", foot_right=f"{base_rate:.2f}")
    with c2: kpi_card("Top Feature", top_feat_name, unit="→ PIT",
                      foot_left="Mean |SHAP|", foot_right=f"+{top_feat_val:.3f}")
    with c3: kpi_card("Counter Feat", counter_name, unit="→ STAY",
                      foot_left="Mean SHAP", foot_right=f"{counter_val:.3f}")
    with c4: kpi_card("Features", str(len(feature_cols)), unit="total",
                      foot_left="Kalman + gap + SC", foot_right="")

    col_a, col_b = st.columns(2)
    with col_a:
        section_card_open("Feature impact · last lap",
                          "Signed SHAP values · red → PIT · green → STAY")
        try:
            fig_local = build_shap_bars(data, feat_view, scope="local")
            st.plotly_chart(fig_local, use_container_width=True, config={"displayModeBar": False})
        except Exception as e:
            st.warning(f"Chart error: {e}")
        section_card_close()
    with col_b:
        section_card_open("Global importance", "Mean |SHAP| across all laps · top 12")
        try:
            fig_global = build_shap_bars(data, feat_view, scope="global")
            st.plotly_chart(fig_global, use_container_width=True, config={"displayModeBar": False})
        except Exception as e:
            st.warning(f"Chart error: {e}")
        section_card_close()


# ─── 9. HELPERS ───────────────────────────────────────────────────────────

def _fmt_lap(seconds: float) -> str:
    if seconds is None or np.isnan(seconds):
        return "–"
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m}:{s:06.3f}"


# ─── 10. APP ENTRY ────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="FaastF1 · Strategy Terminal",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Load models once at startup
    xgb_binary = _load_xgb_binary()
    xgb_multi  = _load_xgb_multi()

    # Initialise session state
    for key in ["data", "drivers", "last_load_source"]:
        if key not in st.session_state:
            st.session_state[key] = None

    state = render_sidebar(xgb_binary, xgb_multi)

    # ── Load button ──────────────────────────────────────────────────────
    if state["load"]:
        with st.spinner(f"Loading {state['season']} {state['gp']}…"):
            try:
                data = load_session_data(state["season"], state["gp"])
                st.session_state.data    = data
                st.session_state.drivers = data["drivers"]
                st.session_state.last_load_source = "parquet" if True else "live"
            except Exception as e:
                st.error(f"Failed to load session: {e}")
                st.stop()

    # ── Nothing loaded yet ───────────────────────────────────────────────
    if st.session_state.data is None:
        st.markdown(f"""
        <div style="padding:60px 40px;text-align:center;color:{COLORS['text_2']};">
          <div style="font-size:48px;margin-bottom:12px;">🏎</div>
          <div style="font-size:18px;font-weight:700;color:{COLORS['text']};
                      letter-spacing:0.06em;margin-bottom:8px;">
            FAASTF1 · STRATEGY TERMINAL
          </div>
          <div style="font-size:12px;letter-spacing:0.1em;">
            Select a season and Grand Prix in the sidebar, then click ▸ LOAD SESSION
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    data   = st.session_state.data
    driver = state["driver"]

    # ── Title strip (real data) ──────────────────────────────────────────
    total_laps = data["total_laps"]
    st.markdown(f"""
    <div style="display:flex;justify-content:space-between;align-items:center;
                padding:6px 0 14px;border-bottom:1px solid {COLORS['line']};
                margin-bottom:14px;">
      <div>
        <div style="font-weight:700;font-size:15px;letter-spacing:0.02em;">
          {state['gp'].upper()} · <span style="color:{COLORS['accent']}">{state['season']}</span>
        </div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:11px;
                    color:{COLORS['text_2']};letter-spacing:0.04em;">
          RACE · {driver} · Model: {state['model']} · Conf {state['confidence']:.0%}
        </div>
      </div>
      <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:{COLORS['text_3']};">
        {len(data['drivers'])} DRIVERS · {total_laps} LAPS
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Race status banner (only when SC/VSC actually occurred) ──────────
    if data["sc_active"]:
        race_banner("SC", "Safety Car deployed during this race")
    elif data["vsc_active"]:
        race_banner("VSC", "Virtual Safety Car deployed during this race")

    # ── Build filtered feature view ───────────────────────────────────────
    label_df = data["label_df"]
    feat_df  = label_df if label_df is not None else data["feat_df"]

    if state["exclude_sc"] and "SafetyCarPit" in feat_df.columns:
        feat_df = feat_df[feat_df["SafetyCarPit"] == 0].copy()

    feat_view = feat_df[feat_df["Driver"] == driver].copy() if driver != "All" else feat_df.copy()

    # ── Tabs ─────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "01  TYRE DEGRADATION",
        "02  PIT PROBABILITY",
        "03  STRATEGY TIMELINE",
        "04  COMPOUND REC",
        "05  SHAP EXPLAIN",
    ])
    with tabs[0]: tab_degradation(state, data, feat_view)
    with tabs[1]: tab_pit_probability(state, data, feat_view)
    with tabs[2]: tab_strategy_timeline(state, data, feat_view)
    with tabs[3]: tab_compound_rec(state, data, feat_view)
    with tabs[4]: tab_shap(state, data, feat_view)


if __name__ == "__main__":
    main()
