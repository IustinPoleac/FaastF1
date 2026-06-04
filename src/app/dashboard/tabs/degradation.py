"""Tab 01 — Tyre Degradation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import plotly.graph_objects as go

from src.config import KF_CLIFF_THRESHOLD
from src.models.degradation import get_compound_deg_summary
from ..charts import build_degradation_scatter, build_kf_rate_chart
from ..components import (
    cached_figure, cliff_badge, compound_badge, kpi_row, section_card_close, section_card_open, safe_warn,)
from ..session import SessionData
from ..theme import COLORS, COMPOUND_COLOR, apply_theme, compound_pattern
from ._helpers import fmt_lap, laps_to_cliff

_PLOTLY_CFG = {"displayModeBar": False}


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    driver = state["driver"]

    kf = data.kf_df
    kf_drv = kf[kf["Driver"] == driver] if driver != "All" else kf

    rates_series   = kf_drv["KF_DegRate"].dropna()
    last_rate      = float(rates_series.iloc[-1]) if not rates_series.empty else None
    prev_rate      = float(rates_series.iloc[-2]) if len(rates_series) >= 2 else None
    last_compound  = kf_drv["Compound"].dropna().iloc[-1] if not kf_drv.empty else "–"
    last_stint     = int(kf_drv["Stint"].dropna().iloc[-1]) if not kf_drv.empty else "–"
    best_lap       = kf_drv["LapTimeSeconds"].min() if "LapTimeSeconds" in kf_drv.columns else None

    rate_delta_str = ""
    if last_rate is not None and prev_rate is not None:
        rate_delta_str = f"{(last_rate - prev_rate):+.3f}"

    field_median = data.kf_df["LapTimeSeconds"].median() if "LapTimeSeconds" in data.kf_df.columns else None
    pace_delta = (
        kf_drv["LapTimeSeconds"].iloc[-5:].mean() - field_median
        if (field_median is not None and not kf_drv.empty) else None
    )
    if pace_delta is not None and pd.isna(pace_delta):
        pace_delta = None
    pace_delta_str = f"{pace_delta:+.2f}" if pace_delta is not None else ""

    cliff_label = laps_to_cliff(data, driver)

    cliff_str  = cliff_label if cliff_label is not None else "–"
    cliff_tone = (
        "accent" if cliff_label is not None and str(cliff_label).lstrip("~") in ("0", "1", "2")
        else "warn"
    )
    kpi_row([
        dict(label="Current Deg Rate",
             value=f"{last_rate:.3f}" if last_rate is not None else "–",
             unit="s/lap",
             foot_left="Kalman filtered",
             foot_right="",
             delta=rate_delta_str),
        dict(label="Laps to Cliff", value=str(cliff_str), unit="laps",
             tone=cliff_tone,
             foot_left="Kalman extrapolation",
             foot_right=f"KF threshold {KF_CLIFF_THRESHOLD}"),
        dict(label="Stint Best",
             value=fmt_lap(best_lap) if best_lap else "–",
             unit="lap time",
             foot_left=last_compound if driver != "All" else "field best",
             foot_right=f"Stint {last_stint}" if driver != "All" else ""),
        dict(label="Pace Δ Field",
             value=f"{pace_delta:+.2f}" if pace_delta is not None else "–",
             unit="median Δ",
             tone="accent" if (pace_delta is not None and pace_delta > 0) else "default",
             foot_left="Rolling 5 laps",
             delta=pace_delta_str,
             invert_delta=True),
    ])

    legend = compound_badge("SOFT") + compound_badge("MEDIUM") + compound_badge("HARD")

    deg_sub = (
        "Field median ± IQR band per compound · hover for lap count"
        if driver == "All" else
        "Kalman trend per stint · orange dash = median lap time at cliff laps"
    )
    _s, _g, _d = state["season"], state["gp"], driver
    lap_badges = legend + (cliff_badge() if driver != "All" else "")
    section_card_open(
        "Lap time vs. Tyre Age",
        deg_sub,
        right_html=lap_badges,
    )
    try:
        fig = cached_figure(
            f"deg_scatter_badges_v6_{_s}_{_g}_{_d}",
            lambda: build_degradation_scatter(data, driver),
        )
        st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CFG)
    except (KeyError, ValueError) as e:
        safe_warn("Chart error", e)
    section_card_close()

    kf_sub = (
        "Mean ± 1σ ribbon per compound across field · — = cliff threshold"
        if driver == "All" else
        f"Smoothed deg rate per stint · orange dash = KF cliff ({KF_CLIFF_THRESHOLD}) · chips above"
    )
    cliff_warn = cliff_label is not None and str(cliff_label).lstrip("~") in ("0", "1", "2", "NOW")
    kf_badges = legend + cliff_badge()
    section_card_open(
        "Kalman Filter — Live Degradation Rate",
        kf_sub,
        warn=cliff_warn,
        right_html=kf_badges,
    )
    try:
        _cur_lap = (
            int(feat_view["LapNumber"].max())
            if not feat_view.empty and "LapNumber" in feat_view.columns
            else 0
        )
        fig2 = cached_figure(
            f"kf_rate_badges_v7_{_s}_{_g}_{_d}_{_cur_lap}",
            lambda cur=_cur_lap: build_kf_rate_chart(data, driver, current_lap=cur),
        )
        st.plotly_chart(fig2, use_container_width=True, config=_PLOTLY_CFG)
    except (KeyError, ValueError) as e:
        safe_warn("Chart error", e)
    section_card_close()

    with st.expander("Supporting analysis — Compound degradation rates", expanded=False):
        section_card_open(
            "Compound Degradation Rates",
            "Mean deg rate (s/lap) · σ shown in hover · linear regression across stints",
        )
        try:
            deg_df = data.deg_df
            if not deg_df.empty:
                summary = get_compound_deg_summary(deg_df).sort_values("AvgDegRate", ascending=True)
                bar_colors = [COMPOUND_COLOR.get(c, COLORS["text_3"]) for c in summary["Compound"]]
                bar_patterns = [compound_pattern(c) for c in summary["Compound"]]
                fig_deg = go.Figure(go.Bar(
                    x=summary["AvgDegRate"],
                    y=summary["Compound"],
                    orientation="h",
                    marker=dict(color=bar_colors, line=dict(width=0),
                                pattern=dict(shape=bar_patterns, fgopacity=0.35,
                                             size=6, solidity=0.30)),
                    text=summary["AvgDegRate"].round(3).astype(str) + " s/lap",
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono", size=11, color=COLORS["text_2"]),
                    customdata=summary[["MedDegRate", "N", "StdDegRate"]].values,
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Mean: %{x:.3f} s/lap<br>"
                        "Median: %{customdata[0]:.3f} s/lap<br>"
                        "σ: %{customdata[2]:.3f} s/lap<br>"
                        "Stints: %{customdata[1]}<extra></extra>"
                    ),
                ))
                xmax = summary["AvgDegRate"].max() * 1.3
                fig_deg.update_layout(
                    xaxis_title="Degradation rate (s/lap)",
                    yaxis_title="",
                    xaxis=dict(range=[0, xmax]),
                )
                fig_deg = apply_theme(fig_deg, height=200)
                fig_deg.update_layout(
                    xaxis=dict(range=[0, xmax], showgrid=False, zeroline=False),
                    yaxis=dict(showgrid=False),
                )
                st.plotly_chart(
                    fig_deg,
                    use_container_width=True,
                    config=_PLOTLY_CFG,
                )
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()
