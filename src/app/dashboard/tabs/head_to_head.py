"""Tab — Driver Head-to-Head."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import (
    _esc, cached_figure, compound_badge, kpi_row, section_card_close, section_card_open, safe_warn,)
from ..session import SessionData
from ..theme import COLORS, apply_theme, driver_colors, hex_to_rgba, empty_fig
from ._helpers import fmt_lap
from ._metrics import driver_pits as _driver_pits


# ── chart builders ────────────────────────────────────────────────────────────

def _radar_chart(
    laps: pd.DataFrame, kf_df: pd.DataFrame,
    d1: str, d2: str,
    color1: str, color2: str,
) -> go.Figure:
    """Scatterpolar comparing two drivers across 5 normalised dimensions."""
    dims = ["Pace", "Consistency", "Tyre\nMgmt", "Stint\nLength", "Position"]

    def _scores(drv: str) -> list[float]:
        sub = laps[laps["Driver"] == drv]
        if sub.empty:
            return [0.0] * 5

        # 1. Pace: inverse of best lap normalised to field best.
        field_best = laps["LapTimeSeconds"].min() if "LapTimeSeconds" in laps.columns else 1.0
        best_lap = sub["LapTimeSeconds"].min() if "LapTimeSeconds" in sub.columns else field_best
        pace = float(field_best / best_lap) if best_lap and best_lap > 0 else 0.5

        # 2. Consistency: 1 / (1 + coefficient_of_variation).
        lt = sub["LapTimeSeconds"].dropna()
        cv = (lt.std() / lt.mean()) if len(lt) >= 3 and lt.mean() > 0 else 0.1
        consistency = 1.0 / (1.0 + float(cv) * 10)

        # 3. Tyre management: inverse of mean KF deg rate.
        kf_drv = kf_df[kf_df["Driver"] == drv]
        field_deg = kf_df["KF_DegRate"].dropna().mean() if not kf_df.empty else 0.1
        drv_deg = kf_drv["KF_DegRate"].dropna().mean() if not kf_drv.empty else field_deg
        drv_deg = float(drv_deg) if drv_deg and not np.isnan(drv_deg) else float(field_deg)
        tyre_mgmt = float(field_deg) / max(drv_deg, 1e-6) if field_deg > 0 else 0.5

        # 4. Stint length: mean laps per stint vs field.
        if "Stint" in sub.columns:
            stint_len = sub.groupby("Stint").size().mean()
            field_avg = (
                laps.groupby(["Driver", "Stint"]).size()
                .groupby(level=0).mean().mean()
                if "Stint" in laps.columns else float(stint_len)
            )
            stint = float(stint_len) / max(float(field_avg), 1e-6)
        else:
            stint = 0.5

        # 5. Average running position (inverted: lower pos number = better).
        if "Position" in sub.columns:
            avg_pos = sub["Position"].dropna().mean()
            max_pos = laps["Position"].dropna().max() or 20
            pos_score = 1.0 - (float(avg_pos) - 1.0) / max(float(max_pos) - 1.0, 1.0)
        else:
            pos_score = 0.5

        return [pace, consistency, tyre_mgmt, stint, pos_score]

    raw1 = _scores(d1)
    raw2 = _scores(d2)

    # Normalise so each pair sums to 1 (relative strength), clip to [0.1, 1].
    def _norm_pair(a: float, b: float) -> tuple[float, float]:
        total = a + b
        if total < 1e-9:
            return 0.5, 0.5
        return float(np.clip(a / total, 0.1, 0.9)), float(np.clip(b / total, 0.1, 0.9))

    scores1, scores2 = zip(*(_norm_pair(a, b) for a, b in zip(raw1, raw2)))
    # Close the polygon
    cats = dims + [dims[0]]
    s1_closed = list(scores1) + [scores1[0]]
    s2_closed = list(scores2) + [scores2[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=s1_closed, theta=cats, name=d1, fill="toself",
        fillcolor=hex_to_rgba(color1, 0.18), line=dict(color=color1, width=2),
        hovertemplate="%{theta}: %{r:.2f}<extra>" + d1 + "</extra>",
    ))
    fig.add_trace(go.Scatterpolar(
        r=s2_closed, theta=cats, name=d2, fill="toself",
        fillcolor=hex_to_rgba(color2, 0.18), line=dict(color=color2, width=2),
        hovertemplate="%{theta}: %{r:.2f}<extra>" + d2 + "</extra>",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True, range=[0, 1], showticklabels=False,
                gridcolor=COLORS["line"], linecolor=COLORS["line"],
            ),
            angularaxis=dict(
                gridcolor=COLORS["line"], linecolor=COLORS["line"],
                tickfont=dict(family="JetBrains Mono", size=10, color=COLORS["text_2"]),
            ),
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
    )
    return apply_theme(fig, height=320)


def _pair_colors(laps: pd.DataFrame, d1: str, d2: str) -> tuple[str, str]:
    """Return display colors for two drivers: team color if known, else accent/inter."""
    palette = driver_colors(laps)
    c1 = palette.get(d1, COLORS["accent"])
    c2 = palette.get(d2, COLORS["stay"])
    # If both drivers share the same team color, nudge d2 to teal to stay
    # distinguishable (teal vs red is colour-vision-deficiency safe).
    if c1 == c2:
        c2 = COLORS["stay"]
    return c1, c2


def _lap_time_comparison(laps: pd.DataFrame, d1: str, d2: str) -> go.Figure:
    fig = go.Figure()
    colors = _pair_colors(laps, d1, d2)
    for drv, color in zip([d1, d2], colors):
        sub = laps[laps["Driver"] == drv].sort_values("LapNumber")
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["LapNumber"], y=sub["LapTimeSeconds"],
            mode="lines", name=drv,
            line=dict(color=color, width=2),
            hovertemplate=f"<b>{drv}</b> L%{{x}}<br>%{{y:.3f}}s<extra></extra>",
        ))
    fig.update_layout(xaxis_title="Lap", yaxis_title="Lap time (s)")
    return apply_theme(fig, height=320)


def _gap_evolution(laps: pd.DataFrame, d1: str, d2: str,
                   color1: str = "", color2: str = "") -> go.Figure:
    """Gap at the finish line on each lap: positive = d1 leads d2.

    Read from the session clock. Adding up lap times drifts by a whole pit stop
    as soon as one driver's in-lap or out-lap is missing.
    """
    if "TimeSeconds" not in laps.columns:
        return empty_fig(height=260)

    s1 = laps[laps["Driver"] == d1].set_index("LapNumber")["TimeSeconds"].dropna()
    s2 = laps[laps["Driver"] == d2].set_index("LapNumber")["TimeSeconds"].dropna()
    common = s1.index.intersection(s2.index)
    if common.empty:
        return empty_fig(height=260)

    gap = s2.loc[common] - s1.loc[common]
    c1 = color1 or COLORS["inter"]
    c2 = color2 or COLORS["accent"]

    # Split into positive (d1 leads) and negative (d2 leads) segments for dual fill.
    gap_pos = gap.clip(lower=0)
    gap_neg = gap.clip(upper=0)
    hover_labels = [
        f"{d1} leads by {abs(v):.2f}s" if v >= 0 else f"{d2} leads by {abs(v):.2f}s"
        for v in gap.values
    ]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(common), y=gap_pos.values,
        fill="tozeroy", fillcolor=hex_to_rgba(c1, 0.20),
        line=dict(color=c1, width=0), name=f"{d1} ahead",
        hoverinfo="skip", showlegend=True,
    ))
    fig.add_trace(go.Scatter(
        x=list(common), y=gap_neg.values,
        fill="tozeroy", fillcolor=hex_to_rgba(c2, 0.20),
        line=dict(color=c2, width=0), name=f"{d2} ahead",
        hoverinfo="skip", showlegend=True,
    ))
    fig.add_trace(go.Scatter(
        x=list(common), y=gap.values,
        mode="lines",
        line=dict(color=COLORS["text_2"], width=1.5),
        name="Gap",
        customdata=hover_labels,
        hovertemplate="L%{x}<br>%{customdata}<extra></extra>",
        showlegend=False,
    ))
    fig.add_hline(
        y=0, line_dash="dot", line_color=COLORS["line"], line_width=1,
        annotation_text="Equal", annotation_font_color=COLORS["text_3"],
        annotation_position="bottom right",
    )
    # Terminus annotation: show the final gap value at the last lap.
    if not gap.empty:
        last_lap = int(common[-1])
        final_gap = float(gap.iloc[-1])
        leader = d1 if final_gap >= 0 else d2
        leader_color = c1 if final_gap >= 0 else c2
        fig.add_annotation(
            x=last_lap, y=final_gap,
            text=f"{leader} +{abs(final_gap):.2f}s",
            showarrow=True, arrowhead=2, arrowwidth=1.5,
            arrowcolor=leader_color, font=dict(color=leader_color, size=10),
            xanchor="right", ax=-40, ay=-24,
        )
    fig.update_layout(
        xaxis_title="Lap",
        yaxis_title=f"Gap (s) · + = {d1} leads",
    )
    return apply_theme(fig, height=260)


def _deg_comparison(kf_df: pd.DataFrame, d1: str, d2: str) -> go.Figure:
    fig = go.Figure()
    colors = _pair_colors(kf_df, d1, d2)
    for drv, color in zip([d1, d2], colors):
        sub = kf_df[kf_df["Driver"] == drv].dropna(subset=["KF_DegRate"]).sort_values("LapNumber")
        if sub.empty:
            continue
        smoothed = sub["KF_DegRate"].rolling(5, min_periods=1, center=True).mean()
        fig.add_trace(go.Scatter(
            x=sub["LapNumber"], y=smoothed,
            mode="lines", name=drv,
            line=dict(color=color, width=2),
            hovertemplate=f"<b>{drv}</b> L%{{x}}<br>Deg rate: %{{y:.3f}} s/lap<extra></extra>",
        ))
    fig.update_layout(xaxis_title="Lap", yaxis_title="Deg rate (s/lap)")
    return apply_theme(fig, height=280)


# ── renderer ──────────────────────────────────────────────────────────────────

def _drivers_by_finish(laps: pd.DataFrame, drivers: list[str]) -> list[str]:
    """Return drivers sorted by final race position (P1 first). Falls back to alphabetical."""
    if "Position" not in laps.columns:
        return drivers
    final = (
        laps.dropna(subset=["Position"])
        .sort_values("LapNumber")
        .groupby("Driver")["Position"]
        .last()
        .sort_values()
    )
    ordered = [d for d in final.index if d in drivers]
    missing = [d for d in drivers if d not in ordered]
    return ordered + missing


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    laps    = data.laps
    drivers = data.drivers

    if len(drivers) < 2:
        st.info("Need at least 2 drivers loaded to compare.")
        return

    ranked = _drivers_by_finish(laps, drivers)

    # Seed defaults to P1 and P2 finishers when keys are absent (i.e. after a
    # race load). Once set, Streamlit preserves user changes via session_state.
    if "h2h_d1" not in st.session_state and len(ranked) >= 1:
        st.session_state["h2h_d1"] = ranked[0]
    if "h2h_d2" not in st.session_state and len(ranked) >= 2:
        st.session_state["h2h_d2"] = ranked[1]

    # Ensure stored values are still valid for the current race/driver list.
    if st.session_state.get("h2h_d1") not in ranked:
        st.session_state["h2h_d1"] = ranked[0]

    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        d1 = st.selectbox("Driver A", ranked, key="h2h_d1")
    with col_sel2:
        remaining = [d for d in ranked if d != d1]
        # Guard: if h2h_d2 is no longer in remaining, reset to P2 (or first remaining).
        if st.session_state.get("h2h_d2") not in remaining:
            st.session_state["h2h_d2"] = remaining[0] if remaining else ranked[-1]
        d2 = st.selectbox("Driver B", remaining, key="h2h_d2")

    if d1 == d2:
        st.warning("Select two different drivers.")
        return

    # ── KPI comparison ────────────────────────────────────────────────────
    def _driver_stats(drv: str) -> dict:
        sub = laps[laps["Driver"] == drv]
        best = sub["LapTimeSeconds"].min() if "LapTimeSeconds" in sub.columns else None
        pits = _driver_pits(data.all_laps, drv)
        stints = sub["Stint"].nunique() if "Stint" in sub.columns else "–"
        kf_sub = data.kf_df[data.kf_df["Driver"] == drv]
        avg_deg = kf_sub["KF_DegRate"].dropna().mean() if not kf_sub.empty else None
        return dict(best=best, pits=pits, stints=stints, avg_deg=avg_deg)

    s1, s2 = _driver_stats(d1), _driver_stats(d2)
    color1, color2 = _pair_colors(laps, d1, d2)

    st.markdown(f"""
    <div style="display:grid;grid-template-columns:1fr auto 1fr;gap:0;
                margin-bottom:14px;align-items:center;">
      <div style="text-align:center;font-size:22px;font-weight:900;
                  color:{color1};letter-spacing:0.04em;">{_esc(d1)}</div>
      <div style="padding:0 20px;color:{COLORS['text_3']};font-size:13px;
                  font-weight:700;letter-spacing:0.1em;">VS</div>
      <div style="text-align:center;font-size:22px;font-weight:900;
                  color:{color2};letter-spacing:0.04em;">{_esc(d2)}</div>
    </div>
    """, unsafe_allow_html=True)

    b1 = s1["best"] if s1["best"] else None
    b2 = s2["best"] if s2["best"] else None
    if b1 is None and b2 is None:
        diff = 0.0
        winner = "–"
    elif b1 is None:
        diff = float(b2)
        winner = d2
    elif b2 is None:
        diff = -float(b1)
        winner = d1
    else:
        diff = float(b1) - float(b2)
        winner = d1 if diff < 0 else (d2 if diff > 0 else "tie")
    kpi_row([
        dict(label=f"{d1} Best",
             value=fmt_lap(s1["best"]) if s1["best"] else "–", unit="fastest lap"),
        dict(label=f"{d2} Best",
             value=fmt_lap(s2["best"]) if s2["best"] else "–", unit="fastest lap"),
        dict(label="Pace Δ", value=f"{abs(diff):.3f}", unit="s",
             foot_left=f"{winner} faster", foot_right="best lap"),
        dict(label="Pit stops", value=f"{s1['pits']}  vs  {s2['pits']}",
             foot_left=f"{d1} · {d2}", foot_right=f"stints {s1['stints']} · {s2['stints']}"),
    ])

    season = state.get("season")
    gp = state.get("gp")
    pair_key = f"{season}_{gp}_{d1}_{d2}"

    # ── Lap time chart ────────────────────────────────────────────────────
    if "LapTimeSeconds" in laps.columns:
        section_card_open("Lap Time Comparison", f"{d1} vs {d2} · per lap")
        try:
            fig_lap = cached_figure(
                f"h2h_lap_{pair_key}",
                lambda: _lap_time_comparison(laps, d1, d2),
            )
            st.plotly_chart(fig_lap, use_container_width=True, config={"displayModeBar": False})
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()

    # ── Gap evolution + deg rate side by side ─────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        section_card_open("Gap Between Them",
                          f"+ = {d1} leads · − = {d2} leads")
        try:
            fig_gap = cached_figure(
                f"h2h_gap_{pair_key}",
                lambda: _gap_evolution(data.all_laps, d1, d2, color1=color1, color2=color2),
            )
            st.plotly_chart(fig_gap, use_container_width=True, config={"displayModeBar": False})
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()

    with col_b:
        section_card_open("Degradation Rate", "Kalman filtered · 5-lap rolling")
        try:
            fig_deg = cached_figure(
                f"h2h_deg_{pair_key}",
                lambda: _deg_comparison(data.kf_df, d1, d2),
            )
            st.plotly_chart(fig_deg, use_container_width=True, config={"displayModeBar": False})
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()

    # ── Stint comparison table ────────────────────────────────────────────
    if "Stint" in laps.columns and "Compound" in laps.columns:
        section_card_open("Stint Breakdown", f"Side-by-side stints · {d1} vs {d2}")

        _int_cols = ["Stint", "StartLap", "EndLap", "Laps"]

        def _stint_table(drv: str) -> pd.DataFrame:
            sub = laps[laps["Driver"] == drv]
            df = (
                sub.groupby(["Stint", "Compound"])
                .agg(
                    StartLap=("LapNumber", "min"),
                    EndLap=("LapNumber", "max"),
                    Laps=("LapNumber", "count"),
                    BestLap=("LapTimeSeconds", "min"),
                )
                .reset_index()
            )
            for col in _int_cols:
                if col in df.columns:
                    df[col] = df[col].astype("Int64")
            return df

        t1, t2 = _stint_table(d1), _stint_table(d2)
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.caption(d1)
            if not t1.empty:
                st.dataframe(t1.style.format({"BestLap": fmt_lap}),
                             use_container_width=True, hide_index=True)
        with col_t2:
            st.caption(d2)
            if not t2.empty:
                st.dataframe(t2.style.format({"BestLap": fmt_lap}),
                             use_container_width=True, hide_index=True)
        section_card_close()

    # ── Driver profile radar ──────────────────────────────────────────────
    section_card_open(
        "Driver Profile Radar",
        "Relative strengths across 5 dimensions · normalised per pair",
    )
    try:
        fig_radar = cached_figure(
            f"h2h_radar_{pair_key}",
            lambda: _radar_chart(laps, data.kf_df, d1, d2, color1, color2),
        )
        st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            "Pace = best lap vs field · Consistency = inverse lap time variance · "
            "Tyre Mgmt = inverse KF deg rate · Stint Length = avg laps per stint · "
            "Position = avg running position (inverted)"
        )
    except (KeyError, ValueError) as e:
        safe_warn("Radar chart error", e)
    section_card_close()
