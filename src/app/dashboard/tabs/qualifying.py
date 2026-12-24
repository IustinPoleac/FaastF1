"""Tab 10 — Weekend · Qualifying + Sprint.

Four sections:
  1. Grid map — starting grid colored by mandatory start compound + Q2 times
  2. Pre-race strategy preview — expected pit windows computed from quali data alone
  3. Sprint calibration — real-weekend deg rates vs config baseline (sprint weekends only)
  4. Q3 pace delta — run-2 improvement/degradation as an early tyre-stress signal
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data.qualifying import compute_strategy_preview, compute_sprint_calibration
from ..components import kpi_row, section_card_close, section_card_open, cached_figure, safe_warn
from ..session import SessionData
from ..theme import COLORS, COMPOUND_COLOR, apply_theme, hex_to_rgba

_CFG = {"displayModeBar": False}

_STRATEGY_COLOR = {"1-stop": "#27F4D2", "2-stop": COLORS["medium"], "3-stop": COLORS["accent"]}


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def _build_grid_map(quali_df: pd.DataFrame) -> go.Figure:
    """Starting grid table colored by mandatory Q2 compound.

    Each row = one grid position. Color = compound the driver MUST start on.
    Drivers in P11-20 are free to choose, shown in neutral grey.
    """
    fig = go.Figure()
    if quali_df.empty:
        return apply_theme(fig, height=420)

    df = quali_df.sort_values("GridPos").reset_index(drop=True)

    colors = []
    for _, row in df.iterrows():
        if bool(row.get("IsMandatoryStart", False)):
            colors.append(COMPOUND_COLOR.get(str(row.get("Q2Compound", "")), COLORS["text_3"]))
        else:
            colors.append(COLORS["surface_2"] if COLORS.get("surface_2") else "#212121")

    # Format gap text
    def _gap_str(v):
        if pd.isna(v) or not np.isfinite(float(v)):
            return "–"
        return f"+{float(v):.3f}s" if float(v) > 0 else "POLE"

    gap_text = df["GapToP1"].apply(_gap_str)
    compound_text = df.apply(
        lambda r: str(r.get("Q2Compound", "–")) if bool(r.get("IsMandatoryStart", False)) else "FREE",
        axis=1,
    )
    strategy_text = df.get("StrategyPrediction", pd.Series(["–"] * len(df)))
    momentum_text = df.get("MomentumScore", pd.Series([np.nan] * len(df))).apply(
        lambda v: f"{float(v):+.2f}" if pd.notna(v) and np.isfinite(float(v)) else "–"
    )

    fig.add_trace(go.Table(
        header=dict(
            values=["<b>P</b>", "<b>Driver</b>", "<b>Start Tyre</b>",
                    "<b>Gap to Pole</b>", "<b>Strategy Est.</b>", "<b>Momentum</b>"],
            fill_color=COLORS.get("surface", "#1A1A1A"),
            font=dict(color=COLORS["text"], family="JetBrains Mono", size=11),
            align="center",
            line_color=COLORS["line"],
        ),
        cells=dict(
            values=[
                df["GridPos"].astype(str),
                df["Driver"],
                compound_text,
                gap_text,
                strategy_text,
                momentum_text,
            ],
            fill_color=[
                [COLORS.get("surface", "#1A1A1A")] * len(df),
                [COLORS.get("surface", "#1A1A1A")] * len(df),
                colors,
                [COLORS.get("surface", "#1A1A1A")] * len(df),
                [_STRATEGY_COLOR.get(str(s), COLORS["text_3"]) for s in strategy_text],
                [COLORS.get("surface", "#1A1A1A")] * len(df),
            ],
            font=dict(color=COLORS["text"], family="JetBrains Mono", size=11),
            align="center",
            line_color=COLORS["line"],
            height=26,
        ),
    ))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    return apply_theme(fig, height=max(350, len(df) * 26 + 60))


def _build_strategy_gantt(preview_df: pd.DataFrame, total_laps: int) -> go.Figure:
    """Pre-race strategy Gantt: expected first stint + pit window per driver.

    Each bar starts at lap 1 (mandatory compound) and ends at the expected pit.
    A shaded zone shows the ±3 lap uncertainty band. Colors = tyre compounds.
    """
    fig = go.Figure()
    if preview_df.empty:
        return apply_theme(fig, height=420)

    df = preview_df.sort_values("GridPos", ascending=False)
    drivers = df["Driver"].tolist()

    for _, row in df.iterrows():
        drv = row["Driver"]
        compound = str(row.get("Q2Compound", "MEDIUM")) if bool(row.get("IsMandatoryStart", False)) else "FREE"
        color = COMPOUND_COLOR.get(compound, COLORS["text_3"])
        pit1 = int(row.get("ExpectedPit1", 20))
        lo = int(row.get("ExpectedPit1Lo", pit1 - 3))
        hi = int(row.get("ExpectedPit1Hi", pit1 + 3))

        # First stint bar
        fig.add_trace(go.Bar(
            x=[pit1], y=[drv],
            base=[0],
            orientation="h",
            marker=dict(color=color, opacity=0.85, line=dict(width=0)),
            name=compound,
            legendgroup=compound,
            showlegend=False,
            hovertemplate=(
                f"<b>{drv}</b><br>"
                f"Start: {compound}<br>"
                "Expected pit: L%{x}<extra></extra>"
            ),
        ))

        # Uncertainty band (pit window)
        fig.add_trace(go.Bar(
            x=[hi - lo], y=[drv],
            base=[lo],
            orientation="h",
            marker=dict(color=hex_to_rgba(color, 0.25), line=dict(width=0)),
            showlegend=False,
            hoverinfo="skip",
        ))

    # Vertical reference: lap 20, 40 marks
    for lap in [20, 40]:
        if lap < total_laps:
            fig.add_vline(x=lap, line_dash="dot", line_color=COLORS["line"],
                          line_width=1, opacity=0.5)

    fig.update_layout(
        barmode="overlay",
        xaxis=dict(title="Race Lap", range=[0, total_laps + 2]),
        yaxis=dict(title="", categoryorder="array", categoryarray=drivers),
        showlegend=False,
    )
    return apply_theme(fig, height=max(350, len(drivers) * 26 + 60))


def _build_sprint_calibration_chart(cal_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing sprint KF rate to historical baseline per compound."""
    fig = go.Figure()
    if cal_df.empty:
        return apply_theme(fig, height=260)

    compounds = cal_df["Compound"].tolist()
    colors = [COMPOUND_COLOR.get(c, COLORS["text_3"]) for c in compounds]

    fig.add_trace(go.Bar(
        name="Sprint rate",
        x=cal_df["Compound"],
        y=cal_df["SprintKFRate"],
        marker_color=colors,
        customdata=cal_df[["BaselineRate", "CalibrationFactor", "AdjustedMaxStint", "Delta_pct"]].values,
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Sprint KF rate: %{y:.4f} s/lap<br>"
            "Baseline: %{customdata[0]:.4f} s/lap<br>"
            "Calibration factor: %{customdata[1]:.2f}×<br>"
            "Adjusted max stint: %{customdata[2]} laps<br>"
            "Delta: %{customdata[3]:+.1f}%<extra></extra>"
        ),
    ))
    fig.add_trace(go.Bar(
        name="Baseline (config × mult)",
        x=cal_df["Compound"],
        y=cal_df["BaselineRate"],
        marker=dict(
            color=[hex_to_rgba(c, 0.35) for c in colors],
            line=dict(color=colors, width=1.5),
        ),
        hovertemplate="Baseline: %{y:.4f} s/lap<extra></extra>",
    ))

    fig.update_layout(
        barmode="group",
        xaxis_title="Compound",
        yaxis_title="KF Deg Rate (s/lap)",
    )
    return apply_theme(fig, height=260)


def _build_q3_delta_chart(quali_df: pd.DataFrame) -> go.Figure:
    """Q3 pace delta: last flying lap − first flying lap per driver.

    Positive = degraded on run 2 (tyre stress). Negative = improved (track evo).
    """
    fig = go.Figure()
    if quali_df.empty or "Q3Delta" not in quali_df.columns:
        return apply_theme(fig, height=280)

    q3 = quali_df.dropna(subset=["Q3Delta"]).sort_values("GridPos")
    if q3.empty:
        return apply_theme(fig, height=280)

    colors = [COLORS["accent"] if float(v) > 0 else COLORS["stay"] for v in q3["Q3Delta"]]

    fig.add_trace(go.Bar(
        x=q3["Q3Delta"],
        y=q3["Driver"],
        orientation="h",
        marker_color=colors,
        text=q3["Q3Delta"].apply(lambda v: f"{float(v):+.3f}s"),
        textposition="outside",
        textfont=dict(family="JetBrains Mono", size=10, color=COLORS["text_2"]),
        hovertemplate="<b>%{y}</b><br>Q3 run2 − run1: %{x:+.3f}s<extra></extra>",
    ))
    fig.add_vline(x=0, line_color=COLORS["line"])
    fig.update_layout(
        xaxis_title="Lap time delta (s)  red = degraded · teal = improved",
        yaxis_title="",
    )
    return apply_theme(fig, height=max(280, len(q3) * 30 + 60))


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    season = state.get("season")
    gp = state.get("gp")

    if data.quali_df is None or data.quali_df.empty:
        st.warning(
            f"Qualifying data unavailable for **{season} {gp}**. "
            "FastF1 may not have indexed this session yet, or the qualifying session hasn't occurred."
        )
        if st.button("Retry — load from FastF1", key="quali_retry"):
            from src.data.qualifying import extract_quali_df as _extract
            with st.spinner("Fetching qualifying session from FastF1…"):
                try:
                    _df = _extract(season, gp)
                    if _df is not None and not _df.empty:
                        st.session_state.data = SessionData(
                            **{
                                **{f: getattr(data, f) for f in data.__dataclass_fields__},
                                "quali_df": _df,
                            }
                        )
                        st.rerun()
                    else:
                        st.error(
                            f"FastF1 returned no qualifying data for {season} {gp}. "
                            "The session may not be indexed yet — try again after the race weekend."
                        )
                except Exception as exc:
                    safe_warn("Qualifying could not be loaded", exc)
        return

    quali_df = data.quali_df.copy()
    sprint_laps = data.sprint_laps
    is_sprint = data.is_sprint_weekend
    circuit_mult = float(
        feat_view["CircuitDegMultiplier"].iloc[-1]
        if not feat_view.empty and "CircuitDegMultiplier" in feat_view.columns
        else 1.0
    )
    total_laps = data.total_laps or 57

    # ── Compute preview (strategy projections) ──────────────────────────────
    preview_df = compute_strategy_preview(quali_df, total_laps, circuit_mult)

    # ── KPI row ─────────────────────────────────────────────────────────────
    pole_driver = (
        quali_df[quali_df["GridPos"] == 1]["Driver"].iloc[0]
        if not quali_df[quali_df["GridPos"] == 1].empty else "–"
    )
    pole_time_s = (
        float(quali_df[quali_df["GridPos"] == 1]["Q3Seconds"].iloc[0])
        if not quali_df[quali_df["GridPos"] == 1].empty else None
    )
    pole_str = (
        f"{int(pole_time_s // 60)}:{pole_time_s % 60:06.3f}"
        if pole_time_s and np.isfinite(pole_time_s) else "–"
    )
    q3_range = (
        round(float(quali_df["Q3Seconds"].dropna().max() - quali_df["Q3Seconds"].dropna().min()), 3)
        if quali_df["Q3Seconds"].notna().any() else None
    )
    q2_rule = int(season) <= 2021
    mandatory_stops = len(preview_df[preview_df["IsMandatoryStart"]]) if not preview_df.empty else 0

    kpi_row([
        dict(label="Pole Position", value=pole_driver, unit="",
             tone="accent", foot_left=pole_str, foot_right="Q3 fastest"),
        dict(label="Q3 Field Range", value=f"{q3_range:.3f}s" if q3_range else "–",
             unit="spread", foot_left="fastest to slowest Q3",
             foot_right="tighter = more undercut risk"),
        dict(label="Mandatory Starts", value=str(mandatory_stops) if q2_rule else "None", unit="drivers",
             foot_left="Q2 tyre rule" if q2_rule else "rule dropped after 2021",
             foot_right="P1–P10" if q2_rule else "free tyre choice"),
        dict(label="Weekend Format",
             value="SPRINT" if is_sprint else "CONV.",
             unit="",
             tone="warn" if is_sprint else "default",
             foot_left="sprint weekend" if is_sprint else "conventional",
             foot_right="sprint data loaded" if (is_sprint and sprint_laps is not None) else ""),
    ])

    # ── Section 1: Grid map ──────────────────────────────────────────────────
    section_card_open(
        "Qualifying Order",
        ("Colour = Q2 tyre the top ten had to start on" if q2_rule else "Start tyre is a free choice since 2022")
        + " · before grid penalties · Strategy Est = 1/2-stop estimate",
    )
    try:
        fig_grid = cached_figure(
            f"grid_map_{season}_{gp}",
            lambda: _build_grid_map(preview_df),
        )
        st.plotly_chart(fig_grid, use_container_width=True, config=_CFG)
        st.caption(
            "Momentum Score: positive = driver improved consistently Q1→Q2→Q3 and on second Q3 run. "
            "High momentum = likely to push hard early → earlier tyre stress."
        )
    except Exception as e:
        safe_warn("Grid map error", e)
    section_card_close()

    # ── Section 2: Pre-race strategy Gantt ──────────────────────────────────
    section_card_open(
        "Pre-race Strategy Preview",
        "Expected first pit window per driver · computed from qualifying data alone · "
        "shaded band = ±3 lap uncertainty",
    )
    st.caption(
        f"Circuit deg multiplier: **{circuit_mult:.2f}×** · "
        f"Pit windows adjusted accordingly."
    )
    try:
        fig_gantt = cached_figure(
            f"strategy_preview_{season}_{gp}_{circuit_mult}",
            lambda cm=circuit_mult, tl=total_laps: _build_strategy_gantt(
                compute_strategy_preview(quali_df, tl, cm), tl
            ),
        )
        st.plotly_chart(fig_gantt, use_container_width=True, config=_CFG)
    except Exception as e:
        safe_warn("Strategy Gantt error", e)
    section_card_close()

    # ── Section 3: Sprint calibration (sprint weekends only) ─────────────────
    if is_sprint and sprint_laps is not None and not sprint_laps.empty:
        cal_df = compute_sprint_calibration(sprint_laps, circuit_mult)
        if not cal_df.empty:
            section_card_open(
                "Sprint Calibration",
                "Sprint KF deg rates vs historical baseline · calibration adjusts compound viability",
            )
            over = cal_df[cal_df["CalibrationFactor"] > 1.15]
            under = cal_df[cal_df["CalibrationFactor"] < 0.85]
            if not over.empty:
                compounds_over = ", ".join(over["Compound"].tolist())
                pct = over["Delta_pct"].max()
                st.warning(
                    f"**{compounds_over}** tyres are **{pct:+.0f}%** more aggressive than "
                    "baseline at this circuit this weekend. "
                    f"Adjusted max stint: {int(over['AdjustedMaxStint'].min())} laps."
                )
            if not under.empty:
                compounds_under = ", ".join(under["Compound"].tolist())
                pct = under["Delta_pct"].min()
                st.info(
                    f"**{compounds_under}** tyres are **{abs(pct):.0f}%** less aggressive than "
                    "baseline — track conditions favour longer stints."
                )

            col_a, col_b = st.columns([2, 1])
            with col_a:
                try:
                    fig_cal = cached_figure(
                        f"sprint_cal_{season}_{gp}",
                        lambda: _build_sprint_calibration_chart(cal_df),
                    )
                    st.plotly_chart(fig_cal, use_container_width=True, config=_CFG)
                except Exception as e:
                    safe_warn("Calibration chart error", e)
            with col_b:
                st.dataframe(
                    cal_df[["Compound", "SprintKFRate", "BaselineRate",
                             "CalibrationFactor", "AdjustedMaxStint", "Delta_pct"]]
                    .rename(columns={
                        "SprintKFRate": "Sprint (s/L)",
                        "BaselineRate": "Baseline (s/L)",
                        "CalibrationFactor": "Factor",
                        "AdjustedMaxStint": "Max Stint",
                        "Delta_pct": "Δ%",
                    })
                    .style.format({
                        "Sprint (s/L)": "{:.4f}",
                        "Baseline (s/L)": "{:.4f}",
                        "Factor": "{:.2f}×",
                        "Max Stint": "{:.0f} laps",
                        "Δ%": "{:+.1f}%",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            section_card_close()

    # ── Section 4: Q3 pace delta ──────────────────────────────────────────────
    if quali_df["Q3Delta"].notna().any():
        section_card_open(
            "Q3 Pace Delta — Tyre Stress Proxy",
            "Run-2 − Run-1 lap time delta · red = tyre degraded on second run · "
            "teal = track evolved / driver improved",
        )
        try:
            fig_delta = cached_figure(
                f"q3_delta_{season}_{gp}",
                lambda: _build_q3_delta_chart(quali_df),
            )
            st.plotly_chart(fig_delta, use_container_width=True, config=_CFG)
            st.caption(
                "Drivers with large positive delta (red) are running the tyre hard — "
                "expect earlier degradation in the race. "
                "Drivers who improved (teal) may have more tyre life in hand."
            )
        except Exception as e:
            safe_warn("Q3 delta chart error", e)
        section_card_close()
