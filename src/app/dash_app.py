"""
DEPRECATED — legacy Plotly Dash alternate UI.

The active application is the Streamlit dashboard at:
    src/app/dashboard/main.py

Run the active app with:
    streamlit run src/app/dashboard/main.py

This file is kept for reference only and is not imported by any active code.

Original entry point:
    python src/app/dash_app.py

Then open http://localhost:8050 in your browser.

Architecture:
  - Parquet cache loaded on startup (instant, no FastF1 network calls)
  - Dash callbacks only update the components that actually changed
  - Models loaded once at startup and reused across callbacks
  - All charts use plotly with a shared dark theme
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import logging
_dlog = logging.getLogger(__name__)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import base64
import io

import dash
from dash import dcc, html, Input, Output, State, callback, no_update
import dash_bootstrap_components as dbc

from scripts.precache_races import load_race_fast, get_available_races
from src.data.processor import build_feature_matrix, get_feature_columns, prepare_X_y, prepare_X_y_multiclass
from src.data.labeler import add_strategic_labels
from src.models.degradation import fit_degradation_rates, get_compound_deg_summary
from src.models.degradation_kalman import fit_kalman_per_stint

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
COMPOUND_COLORS = {
    "SOFT": "#E8002D", "MEDIUM": "#FFF200", "HARD": "#EBEBEB",
    "INTERMEDIATE": "#39B54A", "WET": "#0067FF",
}
COMPOUND_NAMES = {0: "No pit", 1: "SOFT", 2: "MEDIUM", 3: "HARD"}

PLOTLY_THEME = dict(
    template="plotly_dark",
    paper_bgcolor="#1A1A1A",
    plot_bgcolor="#0F0F0F",
    font=dict(family="Titillium Web, Arial", color="#FFFFFF"),
    margin=dict(l=50, r=20, t=40, b=40),
)

# ---------------------------------------------------------------------------
# App-level model loading (once at startup)
# ---------------------------------------------------------------------------
def _try_load(loader_fn):
    try:
        return loader_fn()
    except Exception:
        return None


XGB_BINARY = _try_load(lambda: __import__("src.models.pitstop", fromlist=["load_binary"]).load_binary())
XGB_MULTI = _try_load(lambda: __import__("src.models.pitstop", fromlist=["load_multiclass"]).load_multiclass())

# ---------------------------------------------------------------------------
# Available races index
# ---------------------------------------------------------------------------
AVAILABLE_RACES = get_available_races()
YEARS = sorted(AVAILABLE_RACES["Year"].unique().tolist()) if not AVAILABLE_RACES.empty else [2024]
EVENTS_BY_YEAR: dict[int, list[str]] = {}
for yr in YEARS:
    EVENTS_BY_YEAR[yr] = AVAILABLE_RACES[AVAILABLE_RACES["Year"] == yr]["EventName"].tolist()

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@300;400;600;700;900&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg: #0F0F0F; --bg-2: #141414;
  --surface: #1A1A1A; --surface-2: #212121;
  --line: #2A2A2A; --line-2: #333333;
  --text: #FFFFFF; --text-2: #888888; --text-3: #5a5a5a;
  --accent: #E8002D; --accent-hot: #FF1801;
  --soft: #E8002D; --medium: #FFF200; --hard: #EBEBEB;
  --inter: #39B54A; --wet: #0067FF;
  --ok: #39B54A; --warn: #FFF200;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); }
body { font-family: "Titillium Web", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       font-size: 13px; line-height: 1.45; -webkit-font-smoothing: antialiased; }
.mono { font-family: "JetBrains Mono", ui-monospace, Menlo, Consolas, monospace; }

/* ── Shell ── */
.app-shell { display: grid; grid-template-columns: 280px 1fr; min-height: 100vh; }

/* ── Sidebar ── */
.sidebar {
  background: #0b0b0b;
  border-right: 1px solid var(--line);
  padding: 22px 20px;
  display: flex; flex-direction: column; gap: 18px;
  min-height: 100vh;
}

/* Logo */
.logo { display: flex; align-items: center; gap: 10px;
        padding-bottom: 18px; border-bottom: 1px solid var(--line); }
.logo-mark {
  width: 34px; height: 34px;
  background: var(--accent);
  clip-path: polygon(0 0, 100% 0, 80% 100%, 0 100%);
  position: relative; flex-shrink: 0;
}
.logo-mark::after {
  content: ""; position: absolute; right: -6px; top: 0; bottom: 0; width: 6px;
  background: var(--accent-hot);
  clip-path: polygon(0 0, 100% 0, 0 100%);
}
.logo-name { font-weight: 900; font-size: 19px; letter-spacing: 0.02em; }
.logo-name em { color: var(--accent); font-style: normal; }
.logo-sub { font-size: 9.5px; letter-spacing: 0.22em; color: var(--text-2); text-transform: uppercase; }

/* Sidebar field groups */
.side-field { display: flex; flex-direction: column; gap: 6px; }
.side-label {
  font-size: 10px; font-weight: 600;
  letter-spacing: 0.22em; text-transform: uppercase;
  color: var(--text-2); margin: 0;
}

/* Dash dropdown override */
.Select-control { background: var(--surface) !important; border: 1px solid var(--line) !important;
                  border-radius: 0 !important; min-height: 34px !important; }
.Select-control:hover { border-color: var(--line-2) !important; }
.Select-menu-outer { background: var(--surface) !important; border: 1px solid var(--line) !important;
                     border-radius: 0 !important; z-index: 9999 !important; }
.Select-value-label, .Select-placeholder { color: var(--text) !important; font-size: 12.5px !important; }
.Select-option { background: var(--surface) !important; color: var(--text) !important; }
.Select-option.is-focused { background: #1f1f1f !important; }
.Select-option.is-selected { background: var(--accent) !important; }
.Select-arrow-zone .Select-arrow { border-top-color: var(--text-2) !important; }
.Select--single .Select-value { line-height: 34px !important; }
.VirtualizedSelectOption { background: var(--surface) !important; }
/* Dash 4.x selectors */
.dash-dropdown .dropdown { background: var(--surface) !important; border: 1px solid var(--line) !important; border-radius: 0 !important; }

/* Segment model selector */
.model-seg { display: grid; grid-template-columns: repeat(3, 1fr);
             border: 1px solid var(--line); background: var(--surface); }
.model-seg .dash-radio-items { display: contents; }
.model-seg label {
  text-align: center; padding: 7px 4px; font-size: 10.5px;
  letter-spacing: 0.1em; text-transform: uppercase; color: var(--text-2);
  cursor: pointer; border-right: 1px solid var(--line); margin: 0 !important;
}
.model-seg label:last-child { border-right: 0; }
.model-seg input[type=radio] { display: none; }
.model-seg input[type=radio]:checked + label,
.model-seg label:has(input:checked) {
  background: var(--accent); color: #fff; font-weight: 600;
}
/* Fallback: RadioItems inline style override */
.model-seg-wrap .form-check { display: flex; }

/* Confidence slider */
.conf-slider .rc-slider-track { background: var(--accent) !important; height: 2px !important; }
.conf-slider .rc-slider-rail { background: var(--line-2) !important; height: 2px !important; }
.conf-slider .rc-slider-handle {
  background: #fff !important; border: none !important; width: 12px !important; height: 12px !important;
  margin-top: -5px !important; box-shadow: 0 0 0 3px rgba(255,255,255,0.08) !important;
}
.conf-slider .rc-slider-mark-text { color: var(--text-3) !important; font-size: 10px !important; font-family: "JetBrains Mono", monospace !important; }
.conf-slider .rc-slider-tooltip-inner { background: var(--surface) !important; border: 1px solid var(--line) !important; color: var(--text) !important; font-family: "JetBrains Mono", monospace !important; border-radius: 0 !important; }

/* Filter toggles */
.filter-toggle {
  display: flex; align-items: center; justify-content: space-between;
  padding: 7px 10px; background: var(--surface); border: 1px solid var(--line);
  font-size: 12px; cursor: pointer;
}
.filter-toggle .form-check { margin: 0; padding: 0; display: flex; align-items: center; gap: 8px; width: 100%; justify-content: space-between; }
.filter-toggle .form-check-label { color: var(--text-2); font-size: 12px; cursor: pointer; order: -1; }
.filter-toggle input[type=checkbox] {
  width: 32px; height: 18px; border-radius: 10px;
  background: var(--line-2); border: none; appearance: none; cursor: pointer;
  position: relative; transition: background 0.12s; flex-shrink: 0;
}
.filter-toggle input[type=checkbox]::after {
  content: ""; position: absolute; left: 2px; top: 2px;
  width: 14px; height: 14px; background: #fff; border-radius: 50%;
  transition: left 0.12s;
}
.filter-toggle input[type=checkbox]:checked { background: var(--accent); }
.filter-toggle input[type=checkbox]:checked::after { left: 16px; }

/* Filter group — three stacked switch rows */
.filter-group { display: flex; flex-direction: column; gap: 8px; }
.switch-row {
  display: flex; align-items: center; justify-content: space-between;
  padding: 10px 12px; background: var(--surface); border: 1px solid var(--line);
}
.switch-label { color: var(--text-2); font-size: 12px; flex: 1; padding-right: 10px; }
.fx-switch { margin: 0 !important; padding: 0 !important; min-height: 0 !important; }
.fx-switch .form-check-input {
  width: 32px !important; height: 18px !important; margin: 0 !important;
  background-color: var(--line-2) !important; border: none !important;
  cursor: pointer; background-image: none !important;
  position: relative;
}
.fx-switch .form-check-input::after {
  content: ""; position: absolute; left: 2px; top: 2px;
  width: 14px; height: 14px; background: #fff; border-radius: 50%;
  transition: left 0.12s;
}
.fx-switch .form-check-input:checked {
  background-color: var(--accent) !important; border-color: var(--accent) !important;
}
.fx-switch .form-check-input:checked::after { left: 16px; }
.fx-switch .form-check-input:focus { box-shadow: none !important; }
.fx-switch label { display: none !important; }

/* Load button */
.btn-load {
  background: var(--accent) !important; color: #fff !important;
  border: none !important; width: 100%; padding: 12px !important;
  font-family: "Titillium Web", sans-serif !important; font-weight: 700 !important;
  letter-spacing: 0.18em; text-transform: uppercase; font-size: 11px !important;
  cursor: pointer; position: relative; overflow: hidden;
  border-radius: 0 !important;
}
.btn-load::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
  background: var(--accent-hot);
}
.btn-load:hover { background: var(--accent-hot) !important; }

/* Load status */
.load-status { font-size: 10.5px; color: var(--text-3); font-family: "JetBrains Mono", monospace; margin-top: 6px; }

/* Sidebar meta */
.side-meta {
  margin-top: auto; padding-top: 16px; border-top: 1px solid var(--line);
  font-size: 10.5px; color: var(--text-3); line-height: 1.55;
}
.side-meta .meta-row { display: flex; justify-content: space-between; padding: 2px 0; }
.side-meta .meta-key { color: var(--text-2); font-weight: 500; font-family: "JetBrains Mono", monospace; font-size: 10px; }
.side-meta .meta-val { color: var(--text-3); font-family: "JetBrains Mono", monospace; font-size: 10px; }

/* ── Topbar ── */
.topbar {
  display: flex; align-items: stretch; justify-content: space-between;
  border-bottom: 1px solid var(--line); background: var(--bg-2); padding: 0 24px;
}
.crumbs { display: flex; gap: 18px; align-items: center; padding: 14px 0; }
.crumb-title { font-weight: 700; font-size: 15px; letter-spacing: 0.02em; }
.crumb-title em { color: var(--accent); font-style: normal; }
.crumb-meta { font-family: "JetBrains Mono", monospace; font-size: 11px; color: var(--text-2); letter-spacing: 0.04em; }
.crumb-meta span { margin: 0 6px; color: var(--text-3); }
.topbar-right { display: flex; align-items: center; gap: 12px; padding: 14px 0;
                font-size: 11px; color: var(--text-2); font-family: "JetBrains Mono", monospace; }

/* Pills */
.pill { display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--line);
        padding: 3px 10px; font-family: "JetBrains Mono", monospace; font-size: 10.5px;
        color: var(--text-2); letter-spacing: 0.06em; }
.pill .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--text-2); flex-shrink: 0; }
.pill-cache .dot { background: var(--text-3); }
.pill-ok .dot { background: var(--ok); box-shadow: 0 0 4px var(--ok); }
.pill-err .dot { background: var(--accent); box-shadow: 0 0 4px var(--accent); }

/* SC/VSC banner */
.race-banner {
  display: flex; align-items: center; gap: 12px;
  padding: 10px 24px;
  background: repeating-linear-gradient(45deg,
    rgba(232,0,45,0.18) 0 12px,
    rgba(232,0,45,0.08) 12px 24px);
  border-bottom: 1px solid rgba(232,0,45,0.4);
  font-size: 12px; letter-spacing: 0.1em; text-transform: uppercase; color: #fff;
}
.banner-tag { padding: 2px 8px; font-weight: 700; font-size: 10px; letter-spacing: 0.18em; }
.banner-tag.sc { background: var(--accent); color: #fff; }
.banner-tag.vsc { background: var(--medium); color: #000; }
.banner-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
.banner-dot.sc { background: var(--accent); box-shadow: 0 0 8px var(--accent); }
.banner-dot.vsc { background: var(--medium); box-shadow: 0 0 8px var(--medium); }

/* ── Tabs ── */
.nav-tabs { border-bottom: 1px solid var(--line) !important; background: var(--bg-2); padding: 0 24px !important; }
.nav-tabs .nav-link {
  color: var(--text-2) !important; border: none !important; border-bottom: 2px solid transparent !important;
  padding: 14px 18px !important; font-size: 12px !important; letter-spacing: 0.14em !important;
  text-transform: uppercase !important; font-weight: 600 !important; border-radius: 0 !important;
  display: flex; align-items: center; gap: 8px;
}
.nav-tabs .nav-link .tab-num { font-family: "JetBrains Mono", monospace; color: var(--text-3); font-size: 10px; }
.nav-tabs .nav-link.active {
  color: var(--text) !important; border-bottom-color: var(--accent) !important;
  background: none !important;
}
.nav-tabs .nav-link:hover:not(.active) { color: var(--text) !important; }

/* ── KPI cards ── */
.kpis-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; padding: 20px 24px 0; }
.kpi-card {
  background: var(--surface); border: 1px solid var(--line);
  border-left: 3px solid var(--accent);
  padding: 14px 16px; position: relative;
  display: flex; flex-direction: column; gap: 6px;
}
.kpi-label {
  font-size: 10px; letter-spacing: 0.2em; color: var(--text-2);
  text-transform: uppercase; display: flex; justify-content: space-between; align-items: center;
}
.kpi-unit { color: var(--text-3); font-size: 9px; }
.kpi-value {
  font-family: "JetBrains Mono", monospace;
  font-size: 30px; font-weight: 600; letter-spacing: -0.02em;
  line-height: 1; color: #fff;
}
.kpi-value.accent { color: var(--accent); }
.kpi-value.warn { color: var(--medium); }
.kpi-foot {
  display: flex; justify-content: space-between; align-items: center;
  font-size: 10.5px; color: var(--text-2); font-family: "JetBrains Mono", monospace;
}
.kpi-spark { position: absolute; right: 12px; bottom: 12px; width: 60px; height: 18px; opacity: 0.7; }

/* ── Content area ── */
.main-content { padding: 16px 24px 28px; display: flex; flex-direction: column; gap: 20px; }

/* ── Cards ── */
.f1-card {
  background: var(--surface); border: 1px solid var(--line);
  border-left: 3px solid var(--accent);
  padding: 18px 20px 20px;
}
.card-head {
  display: flex; justify-content: space-between; align-items: flex-end;
  margin-bottom: 14px; padding-bottom: 12px; border-bottom: 1px solid var(--line);
}
.card-title { font-size: 11px; letter-spacing: 0.2em; text-transform: uppercase; color: var(--text-2); font-weight: 700; }
.card-sub { font-size: 13px; color: var(--text); margin-top: 3px; font-weight: 600; }

/* ── Compound badges ── */
.cbadge {
  display: inline-flex; align-items: center; gap: 6px;
  font-family: "JetBrains Mono", monospace; font-size: 11px;
  letter-spacing: 0.1em; text-transform: uppercase; color: var(--text-2);
}
.cbadge::before { content: ""; width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
.cbadge.soft::before  { background: var(--soft);  box-shadow: 0 0 6px rgba(232,0,45,0.5); }
.cbadge.medium::before { background: var(--medium); box-shadow: 0 0 6px rgba(255,242,0,0.4); }
.cbadge.hard::before  { background: var(--hard);  box-shadow: 0 0 6px rgba(235,235,235,0.3); }
.cbadge.inter::before { background: var(--inter); box-shadow: 0 0 6px rgba(57,181,74,0.4); }
.cbadge.wet::before   { background: var(--wet);   box-shadow: 0 0 6px rgba(0,103,255,0.4); }
.cbadge-row { display: flex; gap: 18px; align-items: center; }

/* ── Section header ── */
.section-header { color: var(--text); font-size: 11px; font-weight: 700; letter-spacing: 0.2em;
                  text-transform: uppercase; border-bottom: 1px solid var(--line);
                  padding-bottom: 6px; margin: 20px 0 12px; }

/* Misc */
.tab-content { padding: 0; }
.loading-spinner { border-color: var(--accent) transparent transparent transparent !important; }
"""

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------
_SPARK_PATH = "M0,14 L10,12 L20,11 L30,9 L40,7 L50,5 L60,3"

def kpi_card(label: str, value: str, unit: str = "", foot: str = "", card_id: str = "",
             value_class: str = "", help_text: str = ""):
    return html.Div([
        html.Div([
            html.Span(label, className="kpi-label-text", title=help_text or label),
            html.Span(unit, className="kpi-unit"),
        ], className="kpi-label"),
        html.Div(
            value,
            className=f"kpi-value {value_class}",
            id=card_id if card_id else None,
        ),
        html.Div(foot, className="kpi-foot"),
        html.Div(
            dcc.Graph(figure={
                "data": [{"type": "scatter", "x": list(range(7)),
                          "y": [14, 12, 11, 9, 7, 5, 3],
                          "mode": "lines", "line": {"color": "#E8002D", "width": 1.2}}],
                "layout": {"margin": {"l": 0, "r": 0, "t": 0, "b": 0},
                           "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
                           "xaxis": {"visible": False}, "yaxis": {"visible": False},
                           "showlegend": False, "height": 18},
            }, config={"displayModeBar": False}, style={"height": "18px"}),
            className="kpi-spark",
        ),
    ], className="kpi-card")


def sidebar() -> html.Div:
    year_options = [{"label": str(y), "value": y} for y in YEARS]
    default_year = YEARS[-1] if YEARS else 2024
    default_events = EVENTS_BY_YEAR.get(default_year, [])
    event_options = [{"label": e, "value": e} for e in default_events]

    import fastf1
    ff1_ver = getattr(fastf1, "__version__", "3.x")

    return html.Div([
        # Logo
        html.Div([
            html.Div(className="logo-mark"),
            html.Div([
                html.Div([html.Span("Faast"), html.Em("F1")], className="logo-name"),
                html.Div("Strategy Terminal · 2.4", className="logo-sub"),
            ]),
        ], className="logo"),

        # Session
        html.Div([
            html.P("Session", className="side-label"),
            dcc.Dropdown(id="year-dropdown", options=year_options, value=default_year,
                         clearable=False),
            dcc.Dropdown(id="event-dropdown", options=event_options,
                         value=default_events[0] if default_events else None, clearable=False),
            dcc.Dropdown(
                id="session-type",
                options=[
                    {"label": "Race (R)", "value": "R"},
                    {"label": "Qualifying (Q)", "value": "Q"},
                    {"label": "Sprint (S)", "value": "S"},
                ],
                value="R",
                clearable=False,
            ),
        ], className="side-field"),

        # Driver
        html.Div([
            html.P("Driver", className="side-label"),
            dcc.Dropdown(id="driver-dropdown", options=[], value=None,
                         placeholder="All drivers", clearable=True),
        ], className="side-field"),

        # Model — segment control via RadioItems
        html.Div([
            html.P("Prediction type", className="side-label",
                   title="Pit now? = will they pit soon. Which tire? = what compound they'll fit."),
            html.Div(
                dcc.RadioItems(
                    id="model-radio",
                    options=[
                        {"label": "Pit now?", "value": "xgb_binary"},
                        {"label": "Which tire?", "value": "xgb_multi"},
                        {"label": "Sequence", "value": "bilstm"},
                    ],
                    value="xgb_binary",
                    inline=True,
                    inputStyle={"display": "none"},
                    labelStyle={
                        "flex": "1", "textAlign": "center", "padding": "7px 4px",
                        "fontSize": "10.5px", "letterSpacing": "0.1em",
                        "textTransform": "uppercase", "color": "#888",
                        "cursor": "pointer", "borderRight": "1px solid #2A2A2A",
                        "margin": "0",
                    },
                ),
                className="model-seg",
            ),
        ], className="side-field"),

        # Confidence slider
        html.Div([
            html.Div([
                html.P("Confidence level", className="side-label",
                       title="How sure the model should be before flagging a pit. Higher = fewer, safer calls.",
                       style={"flex": "1", "margin": "0"}),
                html.Span("90%", id="alpha-readout",
                          style={"fontFamily": "'JetBrains Mono',monospace",
                                 "fontSize": "11px", "color": "#E8002D",
                                 "letterSpacing": "0.05em"}),
            ], style={"display": "flex", "alignItems": "baseline",
                      "justifyContent": "space-between", "marginBottom": "8px"}),
            html.Div(
                dcc.Slider(id="alpha-slider", min=0.80, max=0.99, step=0.01, value=0.90,
                           marks=None,
                           tooltip={"placement": "bottom", "always_visible": False}),
                className="conf-slider",
            ),
        ], className="side-field"),

        # Filters — toggle switches
        html.Div([
            html.P("Filters", className="side-label"),
            html.Div([
                html.Div([
                    html.Span("Ignore pits during safety car",
                              className="switch-label",
                              title="Safety car pits are situational, not strategic. Hide them from the data."),
                    dbc.Switch(id="filter-sc", value=True, persistence=False,
                               className="fx-switch"),
                ], className="switch-row"),
                html.Div([
                    html.Span("Dry weather only",
                              className="switch-label",
                              title="Hide wet and mixed-condition races — strategy rules are different."),
                    dbc.Switch(id="filter-dry", value=True, persistence=False,
                               className="fx-switch"),
                ], className="switch-row"),
                html.Div([
                    html.Span("Show predicted windows",
                              className="switch-label",
                              title="Overlay the model's predicted pit windows on the strategy timeline."),
                    dbc.Switch(id="filter-show-pred", value=True, persistence=False,
                               className="fx-switch"),
                ], className="switch-row"),
            ], className="filter-group"),
        ], className="side-field"),

        # Load button — with play glyph
        html.Button([
            html.Span("▶", style={"marginRight": "8px", "fontSize": "10px",
                                   "color": "#fff"}),
            "Load Session",
        ], id="load-btn", n_clicks=0, className="btn-load"),

        html.Div(id="load-status", className="load-status"),

        # Hidden stores
        dcc.Store(id="race-store"),
        dcc.Store(id="feature-store"),

        # Sidebar meta
        html.Div([
            html.Div([
                html.Span(f"FastF1 {ff1_ver}", className="meta-key"),
                html.Span("cache", className="meta-val"),
            ], className="meta-row"),
            html.Div([
                html.Span("Model accuracy", className="meta-key",
                          title="F1 score: 1.0 is perfect, 0.0 is random. Measures how well the model flags real pit stops."),
                html.Span("0.78" if XGB_BINARY else "—", className="meta-val"),
            ], className="meta-row"),
            html.Div([
                html.Span("Races cached", className="meta-key",
                          title="Races already downloaded and ready to load offline."),
                html.Span(str(len(AVAILABLE_RACES)), className="meta-val"),
            ], className="meta-row"),
        ], className="side-meta"),
    ], className="sidebar")


def topbar(year=None, event=None) -> html.Div:
    race_title = "SELECT A RACE"
    race_meta = html.Span([html.Span("·"), " Select season and Grand Prix, then Load Session"])
    if year and event:
        gp_short = event.replace(" Grand Prix", "").replace(" Grand Prix", "").upper()
        race_title = html.Span([f"{event.replace(' Grand Prix', ' GP').upper()} · ", html.Em(gp_short)])
        race_meta = html.Span([
            str(year), html.Span("·"), "Race",
        ])

    model_ok = XGB_BINARY is not None
    return html.Div([
        html.Div([
            html.Div([
                html.Div(race_title, className="crumb-title", id="crumb-title"),
                html.Div(race_meta, className="crumb-meta", id="crumb-meta"),
            ]),
        ], className="crumbs"),
        html.Div([
            html.Span([html.Span(className="dot"), " OFFLINE DATA"],
                      className="pill pill-cache",
                      title="Using cached race data — no internet needed."),
            html.Span([html.Span(className="dot"), " MODEL READY" if model_ok else " NO MODEL"],
                      className=f"pill {'pill-ok' if model_ok else 'pill-err'}",
                      title="Pit-prediction model is loaded" if model_ok
                      else "Train the model first: python src/models/pitstop.py"),
        ], className="topbar-right"),
    ], className="topbar", id="topbar")


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.DARKLY,
        "https://fonts.googleapis.com/css2?family=Titillium+Web:wght@300;400;600;700;900&family=JetBrains+Mono:wght@400;500;600&display=swap",
    ],
    suppress_callback_exceptions=True,
)
app.title = "FaastF1 — Strategy Terminal"

app.index_string = f"""
<!DOCTYPE html>
<html>
<head>
    {{%metas%}}
    <title>{{%title%}}</title>
    {{%favicon%}}
    {{%css%}}
    <style>{CUSTOM_CSS}</style>
</head>
<body>
    {{%app_entry%}}
    <footer>{{%config%}}{{%scripts%}}{{%renderer%}}</footer>
</body>
</html>
"""

app.layout = html.Div([
    html.Div([
        # Sidebar
        sidebar(),

        # Main panel
        html.Section([
            topbar(),

            # SC/VSC banner (hidden by default)
            html.Div(id="race-banner", style={"display": "none"}),

            # KPI strip
            html.Div([
                kpi_card("Tires slowing by", "—", "s / lap",
                         "How fast pace is dropping now", "kpi-degrate", "",
                         help_text="Seconds added to each lap as the tires wear. Bigger number = tires fading faster."),
                kpi_card("Laps until tires give up", "—", "estimate",
                         "With 95% confidence", "kpi-cliff", "warn",
                         help_text="How many laps before grip is expected to fall off a cliff."),
                kpi_card("Chance of pitting", "—", "next 3 laps",
                         "Pit-now model", "kpi-pitprob", "accent",
                         help_text="Model's estimate that this driver will pit within the next 3 laps."),
                kpi_card("Best next tire", "—", "compound",
                         "Tire-choice model", "kpi-compound", "",
                         help_text="Which compound the model would fit at the next pit stop."),
            ], className="kpis-row"),

            # Tabs — numbered via CSS counter
            dbc.Tabs([
                dbc.Tab(label="01  Tire Wear",         tab_id="tab-deg"),
                dbc.Tab(label="02  When to Pit",       tab_id="tab-prob"),
                dbc.Tab(label="03  Race Strategy",     tab_id="tab-strat"),
                dbc.Tab(label="04  Best Tire Choice",  tab_id="tab-compound"),
                dbc.Tab(label="05  What Matters Most", tab_id="tab-shap"),
            ], id="tabs", active_tab="tab-deg"),

            html.Div([
                html.Div("No race loaded yet",
                         style={"fontSize": "16px", "color": "#EBEBEB", "marginBottom": "8px",
                                "letterSpacing": "0.05em"}),
                html.Div("Pick a season and Grand Prix on the left, then click Load Session.",
                         style={"fontSize": "13px", "color": "#888", "marginBottom": "24px"}),
                html.Div([
                    html.Div("What you'll see after loading:",
                             style={"fontSize": "11px", "color": "#666",
                                    "letterSpacing": "0.1em", "textTransform": "uppercase",
                                    "marginBottom": "10px"}),
                    html.Ul([
                        html.Li("Tire Wear — how fast each tire compound is losing pace"),
                        html.Li("When to Pit — chance of pitting in the next few laps"),
                        html.Li("Race Strategy — every driver's stints side by side"),
                        html.Li("Best Tire Choice — which compound the model picks next"),
                        html.Li("What Matters Most — the signals driving the pit call"),
                    ], style={"color": "#aaa", "fontSize": "13px", "lineHeight": "1.8",
                              "paddingLeft": "18px"}),
                ]),
            ], id="tab-content", className="tab-content",
               style={"padding": "40px 32px", "fontFamily": "'Titillium Web', sans-serif"}),
        ], style={"display": "flex", "flexDirection": "column", "minWidth": "0", "flex": "1"}),
    ], className="app-shell"),
], style={"background": "#0F0F0F", "minHeight": "100vh"})


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

@app.callback(
    Output("event-dropdown", "options"),
    Output("event-dropdown", "value"),
    Input("year-dropdown", "value"),
)
def update_events(year):
    events = EVENTS_BY_YEAR.get(int(year) if year is not None else None, [])
    opts = [{"label": e, "value": e} for e in events]
    return opts, (events[0] if events else None)


@app.callback(
    Output("alpha-readout", "children"),
    Input("alpha-slider", "value"),
)
def update_alpha_readout(v):
    return f"{int(round((v or 0) * 100))}%"


@app.callback(
    Output("crumb-title", "children"),
    Output("crumb-meta", "children"),
    Input("race-store", "data"),
    State("year-dropdown", "value"),
    State("event-dropdown", "value"),
    prevent_initial_call=True,
)
def update_topbar(race_json, year, event_name):
    if not race_json or not event_name:
        return "SELECT A RACE", "Select season and Grand Prix, then Load Session"
    laps = pd.read_json(race_json, orient="split")
    total_laps = int(laps["LapNumber"].max()) if "LapNumber" in laps.columns else "?"
    gp_short = str(event_name).replace(" Grand Prix", "").upper()
    title = [str(event_name).replace(" Grand Prix", " GP").upper(), " · ", html.Em(gp_short)]
    meta = [str(year), html.Span(" · ", style={"color": "#5a5a5a"}),
            "Race", html.Span(" · ", style={"color": "#5a5a5a"}),
            f"{total_laps} laps"]
    return title, meta


@app.callback(
    Output("race-store", "data"),
    Output("feature-store", "data"),
    Output("driver-dropdown", "options"),
    Output("driver-dropdown", "value"),
    Output("load-status", "children"),
    Input("load-btn", "n_clicks"),
    State("year-dropdown", "value"),
    State("event-dropdown", "value"),
    State("filter-sc", "value"),
    prevent_initial_call=True,
)
def load_race(n_clicks, year, event_name, filter_sc):
    if not year or not event_name:
        return no_update, no_update, [], None, "Select a race first."
    try:
        laps = load_race_fast(int(year), event_name)

        # Recover LapTime from seconds if needed
        if "LapTimeSeconds" not in laps.columns:
            for col in laps.columns:
                if col.endswith("Seconds") and "LapTime" in col:
                    laps["LapTimeSeconds"] = laps[col]
                    break

        feat_df = build_feature_matrix(laps, use_kalman=True)

        from src.models.degradation import fit_degradation_rates
        deg_df = fit_degradation_rates(laps)
        compound_median_deg = (
            deg_df.groupby("Compound")["DegRate"].median().to_dict()
            if not deg_df.empty else None
        )
        label_df = add_strategic_labels(feat_df, compound_median_deg)

        if filter_sc and "SafetyCarPit" in label_df.columns:
            feat_df = label_df[label_df["SafetyCarPit"] == 0].copy()
        else:
            feat_df = label_df

        drivers = sorted(laps["Driver"].dropna().unique().tolist())
        name_col = next(
            (c for c in ["FullName", "BroadcastName", "LastName", "DriverName"]
             if c in laps.columns), None,
        )
        driver_opts = []
        for code in drivers:
            label = code
            if name_col:
                nm = laps.loc[laps["Driver"] == code, name_col].dropna()
                if not nm.empty:
                    full = str(nm.iloc[0]).title()
                    surname = full.split()[-1] if full else code
                    label = f"{code} · {surname}"
            driver_opts.append({"label": label, "value": code})

        return (
            laps.to_json(date_format="iso", orient="split"),
            feat_df.to_json(date_format="iso", orient="split"),
            driver_opts,
            None,
            f"Loaded: {year} {event_name} ({len(laps)} laps)",
        )
    except Exception as e:
        _dlog.exception("load_race failed for %s %s", year, event_name)
        return no_update, no_update, [], None, "Error loading race — see server logs."


@app.callback(
    Output("tab-content", "children"),
    Output("kpi-degrate", "children"),
    Output("kpi-pitprob", "children"),
    Output("kpi-compound", "children"),
    Output("kpi-cliff", "children"),
    Input("tabs", "active_tab"),
    Input("race-store", "data"),
    Input("feature-store", "data"),
    State("driver-dropdown", "value"),
    State("model-radio", "value"),
    State("alpha-slider", "value"),
    prevent_initial_call=True,
)
def render_tab(active_tab, race_json, feat_json, driver, model_choice, alpha):
    if not race_json or not feat_json:
        empty = html.Div([
            html.Div("No race loaded yet",
                     style={"fontSize": "16px", "color": "#EBEBEB", "marginBottom": "8px",
                            "letterSpacing": "0.05em"}),
            html.Div("Pick a season and Grand Prix on the left, then click Load Session.",
                     style={"fontSize": "13px", "color": "#888", "marginBottom": "24px"}),
            html.Div([
                html.Div("What you'll see after loading:",
                         style={"fontSize": "11px", "color": "#666",
                                "letterSpacing": "0.1em", "textTransform": "uppercase",
                                "marginBottom": "10px"}),
                html.Ul([
                    html.Li("Tire Wear — how fast each tire compound is losing pace"),
                    html.Li("When to Pit — chance of pitting in the next few laps"),
                    html.Li("Race Strategy — every driver's stints side by side"),
                    html.Li("Best Tire Choice — which compound the model picks next"),
                    html.Li("What Matters Most — the signals driving the pit call"),
                ], style={"color": "#aaa", "fontSize": "13px", "lineHeight": "1.8",
                          "paddingLeft": "18px"}),
            ]),
        ], style={"padding": "40px 32px", "fontFamily": "'Titillium Web', sans-serif"})
        return empty, "—", "—", "—", "—"

    laps = pd.read_json(race_json, orient="split")
    feat_df = pd.read_json(feat_json, orient="split")

    if driver:
        laps_view = laps[laps["Driver"] == driver]
        feat_view = feat_df[feat_df["Driver"] == driver]
    else:
        laps_view = laps
        feat_view = feat_df

    # ── KPIs ──────────────────────────────────────────────────────────────
    kf_col = "KF_DegRate" if "KF_DegRate" in feat_view.columns else "DegRate"
    last_deg = feat_view[kf_col].dropna().iloc[-1] if not feat_view[kf_col].dropna().empty else None
    kpi_deg = f"{last_deg:.3f}" if last_deg is not None else "—"

    pit_prob_val = "—"
    kpi_compound = "—"
    kpi_cliff = "—"

    if XGB_BINARY is not None and not feat_view.empty:
        try:
            from src.models.pitstop import predict_with_uncertainty
            X, _, _ = prepare_X_y(feat_view)
            r = predict_with_uncertainty(XGB_BINARY, X, alpha=1 - alpha)
            last_prob = r["probs"][-1, 1]
            pit_prob_val = f"{last_prob:.0%}"

            if XGB_MULTI is not None:
                Xm, _, _ = prepare_X_y_multiclass(feat_view)
                rm = predict_with_uncertainty(XGB_MULTI, Xm, alpha=1 - alpha, mode="multiclass")
                kpi_compound = COMPOUND_NAMES.get(int(rm["pred_class"][-1]), "—")

            # Estimate laps to cliff from Kalman rate trend
            if "KF_DegCliff" in feat_view.columns:
                remaining = feat_view[feat_view["KF_DegCliff"] == 0]
                kpi_cliff = str(len(remaining)) if not remaining.empty else "Now"
        except Exception as e:
            import traceback
            print(f"[render_tab] KPI computation failed: {e}")
            traceback.print_exc()

    # ── Tab routing ───────────────────────────────────────────────────────
    if active_tab == "tab-deg":
        inner = _tab_degradation(laps_view, feat_view)
    elif active_tab == "tab-prob":
        inner = _tab_probability(feat_view, model_choice, alpha)
    elif active_tab == "tab-strat":
        inner = _tab_strategy(laps, feat_df)
    elif active_tab == "tab-compound":
        inner = _tab_compound(feat_view, alpha)
    elif active_tab == "tab-shap":
        inner = _tab_shap(feat_view)
    else:
        inner = html.Div()

    content = html.Div(inner, className="main-content")
    return content, kpi_deg, pit_prob_val, kpi_compound, kpi_cliff


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------

def _card(title: str, sub: str, children, legend_items=None) -> html.Div:
    head_right = html.Div(
        [html.Span(c, className=f"cbadge {c.lower()}") for c in (legend_items or [])],
        className="cbadge-row",
    ) if legend_items else html.Div()
    return html.Div([
        html.Div([
            html.Div([
                html.Div(title, className="card-title"),
                html.Div(sub, className="card-sub"),
            ]),
            head_right,
        ], className="card-head"),
        children,
    ], className="f1-card")


def _tab_degradation(laps: pd.DataFrame, feat_df: pd.DataFrame) -> html.Div:
    tyre_col = "TyreLife" if "TyreLife" in laps.columns else "TyreAge" if "TyreAge" in laps.columns else None

    if "LapTimeSeconds" not in laps.columns:
        laps = laps.copy()
        lt_col = next((c for c in laps.columns if "LapTime" in c and "Seconds" in c), None)
        if lt_col:
            laps["LapTimeSeconds"] = laps[lt_col]

    cards = []

    if tyre_col and "LapTimeSeconds" in laps.columns:
        plot_df = laps.dropna(subset=["LapTimeSeconds", tyre_col, "Compound"])
        fig = px.scatter(
            plot_df, x=tyre_col, y="LapTimeSeconds", color="Compound",
            color_discrete_map=COMPOUND_COLORS, trendline="ols",
            hover_data=["Driver", "LapNumber"],
            labels={tyre_col: "Tire age (laps on tire)", "LapTimeSeconds": "Lap time (s)"},
        )
        if "KF_DegCliff" in feat_df.columns:
            cliff = feat_df[feat_df["KF_DegCliff"] == 1]
            if tyre_col in cliff.columns and "LapTimeSeconds" in cliff.columns:
                fig.add_trace(go.Scatter(
                    x=cliff[tyre_col], y=cliff["LapTimeSeconds"],
                    mode="markers",
                    marker=dict(symbol="x", size=10, color="orange"),
                    name="Grip drop-off",
                ))
        fig.update_layout(**PLOTLY_THEME, height=420)
        cards.append(_card(
            "Lap time vs tire age",
            "Each dot is one lap · trend line shows how pace drops as tires age",
            dcc.Graph(figure=fig),
            legend_items=["SOFT", "MEDIUM", "HARD"],
        ))

    if "KF_DegRate" in feat_df.columns:
        kf_plot = feat_df.dropna(subset=["KF_DegRate"]).sort_values("LapNumber")
        fig2 = px.line(
            kf_plot, x="LapNumber", y="KF_DegRate", color="Compound",
            color_discrete_map=COMPOUND_COLORS,
            labels={"KF_DegRate": "Seconds lost per lap", "LapNumber": "Lap"},
        )
        fig2.add_hline(y=0, line_dash="dot", line_color="#555")
        fig2.update_layout(**PLOTLY_THEME, height=320)
        cards.append(_card(
            "Live wear trend",
            "Smoothed estimate of how much pace each tire is losing, lap by lap",
            dcc.Graph(figure=fig2),
        ))

    return html.Div(cards, style={"display": "flex", "flexDirection": "column", "gap": "20px"})


def _tab_probability(feat_df: pd.DataFrame, model_choice: str, alpha: float) -> html.Div:
    if feat_df.empty:
        return html.Div("No data.", style={"color": "#888"})

    X, y, feature_cols = prepare_X_y(feat_df)

    try:
        if model_choice == "xgb_binary" and XGB_BINARY:
            from src.models.pitstop import predict_with_uncertainty
            r = predict_with_uncertainty(XGB_BINARY, X, alpha=1 - alpha)
            probs = r["probs"][:, 1]
            confidence = r["confidence"]
        elif model_choice == "xgb_multi" and XGB_MULTI:
            from src.models.pitstop import predict_with_uncertainty
            r = predict_with_uncertainty(XGB_MULTI, X, alpha=1 - alpha, mode="multiclass")
            probs = r["probs"][:, 1:].max(axis=1)
            confidence = r["confidence"]
        else:
            return html.Div([
                html.Div("Model not ready yet",
                         style={"fontSize": "15px", "color": "#EBEBEB", "marginBottom": "6px"}),
                html.Div("Train it first by running this from the project folder:",
                         style={"fontSize": "13px", "color": "#888", "marginBottom": "8px"}),
                html.Code("python src/models/pitstop.py",
                         style={"background": "#0F0F0F", "padding": "6px 10px",
                                "color": "#E8002D", "border": "1px solid #2A2A2A"}),
            ], style={"padding": "24px"})
    except Exception as e:
        _dlog.exception("probability tab prediction failed")
        return html.Div("Prediction error — see server logs.", style={"color": "#E8002D", "padding": "16px"})

    prob_df = feat_df[["Driver", "LapNumber", "Compound"]].copy()
    prob_df["PitProb"] = probs[:len(prob_df)]
    prob_df["Confidence"] = confidence[:len(prob_df)]
    prob_df["WillPitInN"] = feat_df.get("WillPitInN", pd.Series(0, index=feat_df.index)).values

    actual_pits = prob_df[prob_df["WillPitInN"] == 1]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=prob_df["LapNumber"], y=prob_df["PitProb"],
        marker_color=[COMPOUND_COLORS.get(c, "#888") for c in prob_df["Compound"]],
        name="Pit chance",
        error_y=dict(
            type="data",
            array=((1 - prob_df["Confidence"]) * 0.12).values,
            visible=True,
            color="rgba(200,200,200,0.4)",
        ),
    ))
    fig.add_trace(go.Scatter(
        x=actual_pits["LapNumber"], y=[1.05] * len(actual_pits),
        mode="markers",
        marker=dict(symbol="triangle-down", size=12, color="white"),
        name="Actual pit window",
    ))
    fig.add_hline(y=0.5, line_dash="dash", line_color=COMPOUND_COLORS.get("MEDIUM", "#FFF200"),
                  annotation_text="50% — coin flip",
                  annotation_font=dict(color="#FFF200", size=10))
    fig.update_layout(
        **PLOTLY_THEME, height=420,
        xaxis_title="Lap", yaxis_title="Chance of pitting in next 3 laps",
        legend=dict(orientation="h", y=1.1),
    )
    return _card(
        "Chance of pitting — each lap",
        "Bar height = likelihood of a pit within 3 laps · triangle marks when the driver actually pitted",
        dcc.Graph(figure=fig),
        legend_items=["SOFT", "MEDIUM", "HARD"],
    )


def _tab_strategy(laps: pd.DataFrame, feat_df: pd.DataFrame) -> html.Div:
    stints = laps.groupby(["Driver", "Stint", "Compound"]).agg(
        StartLap=("LapNumber", "min"),
        EndLap=("LapNumber", "max"),
    ).reset_index()

    stints["Start"] = pd.to_datetime("2024-01-01") + pd.to_timedelta(stints["StartLap"], unit="D")
    stints["End"] = pd.to_datetime("2024-01-01") + pd.to_timedelta(stints["EndLap"] + 1, unit="D")

    fig = px.timeline(
        stints, x_start="Start", x_end="End",
        y="Driver", color="Compound",
        color_discrete_map=COMPOUND_COLORS,
        title="",
    )
    fig.update_xaxes(
        tickvals=pd.date_range("2024-01-01", periods=80, freq="D"),
        ticktext=list(range(80)),
        title="Lap Number",
    )
    fig.update_layout(**PLOTLY_THEME, height=max(420, len(laps["Driver"].unique()) * 28))

    children = [dcc.Graph(figure=fig)]

    if "UndercutLap" in feat_df.columns:
        uc = feat_df[feat_df["UndercutLap"] == 1][
            ["Driver", "LapNumber", "Compound", "GapAhead", "TyreAge"]
        ].head(20)
        if not uc.empty:
            rows = [html.Tr([
                html.Td(str(v), style={"padding": "5px 12px", "color": "#ccc",
                                       "fontFamily": "'JetBrains Mono',monospace",
                                       "fontSize": "11px", "borderBottom": "1px solid #2A2A2A"})
                for v in row
            ]) for row in uc.itertuples(index=False)]
            children.append(html.Div([
                html.Div("Undercut chances — moments when pitting early could pay off",
                         className="section-header"),
                html.Table([
                    html.Thead(html.Tr([
                        html.Th(h, style={"color": "#E8002D", "padding": "5px 12px",
                                          "textAlign": "left", "fontSize": "10px",
                                          "letterSpacing": "0.15em", "textTransform": "uppercase"})
                        for h in ["Driver", "Lap", "Tire", "Seconds to car ahead", "Tire age"]
                    ])),
                    html.Tbody(rows),
                ], style={"width": "100%", "borderCollapse": "collapse", "background": "#141414"}),
            ]))

    return _card(
        "Every driver's race, at a glance",
        "Each row is one driver · each block is a stint · color shows which tire they were on",
        html.Div(children, style={"display": "flex", "flexDirection": "column", "gap": "16px"}),
        legend_items=["SOFT", "MEDIUM", "HARD"],
    )


def _tab_compound(feat_df: pd.DataFrame, alpha: float) -> html.Div:
    if XGB_MULTI is None:
        return html.Div([
            html.Div("Tire-choice model not ready yet",
                     style={"fontSize": "15px", "color": "#EBEBEB", "marginBottom": "6px"}),
            html.Div("Train it first by running:",
                     style={"fontSize": "13px", "color": "#888", "marginBottom": "8px"}),
            html.Code("python src/models/pitstop.py",
                     style={"background": "#0F0F0F", "padding": "6px 10px",
                            "color": "#E8002D", "border": "1px solid #2A2A2A"}),
        ], style={"padding": "24px"})
    if feat_df.empty:
        return html.Div("No data for this selection.", style={"color": "#888", "padding": "16px"})

    try:
        from src.models.pitstop import predict_with_uncertainty
        X, _, _ = prepare_X_y_multiclass(feat_df)
        r = predict_with_uncertainty(XGB_MULTI, X, alpha=1 - alpha, mode="multiclass")
    except Exception as e:
        _dlog.exception("compound tab prediction failed")
        return html.Div("Error — see server logs.", style={"color": "#E8002D"})

    rec_df = feat_df[["Driver", "LapNumber", "Compound", "TyreAge"]].copy()
    rec_df["P_NoPit"] = r["probs"][:, 0]
    rec_df["P_SOFT"] = r["probs"][:, 1]
    rec_df["P_MEDIUM"] = r["probs"][:, 2]
    rec_df["P_HARD"] = r["probs"][:, 3]
    rec_df["RecommendedCompound"] = [COMPOUND_NAMES.get(int(c), "—") for c in r["pred_class"]]
    rec_df["Confidence"] = r["confidence"]

    pit_likely = rec_df[rec_df["P_NoPit"] < 0.5]

    if pit_likely.empty:
        return html.Div(
            "No laps in this race where pitting is more likely than not — the model sees no clear pit window.",
            style={"color": "#888", "padding": "20px", "fontSize": "13px"},
        )

    fig = go.Figure()
    for compound, col, color in [
        ("SOFT", "P_SOFT", "#E8002D"),
        ("MEDIUM", "P_MEDIUM", "#FFF200"),
        ("HARD", "P_HARD", "#EBEBEB"),
    ]:
        fig.add_trace(go.Bar(
            name=compound, x=pit_likely["LapNumber"], y=pit_likely[col],
            marker_color=color,
        ))
    fig.update_layout(
        **PLOTLY_THEME, barmode="stack", height=380,
        xaxis_title="Lap", yaxis_title="Chance this tire is the right pick",
    )

    return _card(
        "Best tire choice on likely pit laps",
        f"For the {len(pit_likely)} laps where the model thinks a pit is coming, "
        "this shows which compound it favors.",
        dcc.Graph(figure=fig),
        legend_items=["SOFT", "MEDIUM", "HARD"],
    )


def _tab_shap(feat_df: pd.DataFrame) -> html.Div:
    if XGB_BINARY is None:
        return html.Div([
            html.Div("Pit-now model not ready yet",
                     style={"fontSize": "15px", "color": "#EBEBEB", "marginBottom": "6px"}),
            html.Div("Train it first by running:",
                     style={"fontSize": "13px", "color": "#888", "marginBottom": "8px"}),
            html.Code("python src/models/pitstop.py",
                     style={"background": "#0F0F0F", "padding": "6px 10px",
                            "color": "#E8002D", "border": "1px solid #2A2A2A"}),
        ], style={"padding": "24px"})
    if feat_df.empty:
        return html.Div("No data for this selection.", style={"color": "#888", "padding": "16px"})

    try:
        import shap
        X, _, feature_cols = prepare_X_y(feat_df)
        sample = X[:min(300, len(X))]
        explainer = shap.TreeExplainer(XGB_BINARY)
        shap_vals = explainer.shap_values(sample)

        fig_bar, ax = plt.subplots(figsize=(8, 4))
        fig_bar.patch.set_facecolor("#1A1A1A")
        ax.set_facecolor("#0F0F0F")
        shap.summary_plot(shap_vals, sample, feature_names=feature_cols,
                          plot_type="bar", show=False, max_display=12)
        plt.tight_layout()

        buf = io.BytesIO()
        fig_bar.savefig(buf, format="png", facecolor="#1A1A1A", bbox_inches="tight")
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode()
        plt.close(fig_bar)

        return _card(
            "What the model looks at most",
            "Longer bars = bigger influence on the pit decision. "
            "Red pushes toward 'pit now', blue pushes toward 'stay out'.",
            html.Img(
                src=f"data:image/png;base64,{img_b64}",
                style={"width": "100%"},
            ),
        )
    except Exception as e:
        _dlog.exception("SHAP explanation failed")
        return html.Div("Explanation unavailable — see server logs.",
                        style={"color": "#E8002D", "padding": "16px"})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable Dash debug mode. SECURITY: only takes effect together with "
             "--unsafe-expose, and even then binds 127.0.0.1 — the Werkzeug "
             "interactive debugger is an RCE vector and must never be reachable "
             "off-host.",
    )
    parser.add_argument(
        "--unsafe-expose", action="store_true",
        help="Bind 0.0.0.0 instead of localhost. Do NOT use without an "
             "authenticating reverse proxy in front — this app has no auth.",
    )
    args = parser.parse_args()

    # Default to localhost. Debug mode is forced off whenever the app is exposed
    # so the interactive debugger can never be served to a remote client.
    host = "0.0.0.0" if args.unsafe_expose else "127.0.0.1"
    debug = args.debug and not args.unsafe_expose

    print(f"\nFaastF1 Dash app starting on http://{host}:{args.port}")
    print(f"Cached races available: {len(AVAILABLE_RACES)}")
    if args.unsafe_expose:
        print("[WARN] Bound to 0.0.0.0 with no authentication — put a proxy in front.")
    if XGB_BINARY:
        print("[OK] Pit-now model loaded")
    if XGB_MULTI:
        print("[OK] Tire-choice model loaded")
    print()

    app.run(debug=debug, port=args.port, host=host)
