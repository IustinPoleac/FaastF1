"""Tab — Season Standings & Driver Consistency."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.data.standings import (
    load_season_results,
    race_results_only,
    compute_cumulative_standings,
    compute_final_summary,
    compute_teammate_delta,
    build_points_grid,
    build_position_delta_grid,
)
from ..components import (
    _esc, cached_value, empty_state, kpi_row, section_card_close, section_card_open,
)
from ..session import SessionData
from ..theme import COLORS, TEAM_COLORS, apply_theme, hex_to_rgba

_PLOTLY_CFG = {"displayModeBar": False}

# F1 championship points palette
_POINTS_SCALE = [
    [0.00, "rgba(30,30,30,1)"],
    [0.20, "rgba(80,40,40,1)"],
    [0.50, "rgba(180,0,40,1)"],
    [0.80, "rgba(232,0,45,1)"],
    [1.00, "rgba(255,180,0,1)"],
]

# Standings sort options → (summary column, ascending). "P" column always shows
# the real championship position regardless of the chosen row order.
_STANDINGS_SORTS: dict[str, tuple[str, bool]] = {
    "Points":         ("TotalPoints", False),
    "Wins":           ("Wins", False),
    "Podiums":        ("Podiums", False),
    "DNFs":           ("DNFs", False),
    "Consistency":    ("ConsistencyScore", False),
    "Δ vs expected":  ("PointsDelta", False),
    "Driver (A–Z)":   ("Driver", True),
}

# Positions-gained colorscale: red (lost) → neutral → teal (gained).
# Teal rather than green keeps the diverging scale legible under red-green CVD.
_DELTA_SCALE = [
    [0.00, "rgba(200,0,40,0.85)"],
    [0.40, "rgba(80,20,20,0.6)"],
    [0.50, "rgba(26,26,26,1)"],
    [0.60, "rgba(18,70,80,0.6)"],
    [1.00, "rgba(34,184,207,0.85)"],
]


def _sparkline_html(values: list[float], color: str = "#E8002D") -> str:
    """Tiny inline SVG polyline showing a points-per-race trend."""
    if not values or len(values) < 2:
        return ""
    w, h = 60, 18
    mn, mx = min(values), max(values)
    rng = mx - mn or 1.0
    pts = " ".join(
        f"{i * w / max(len(values) - 1, 1):.1f},{h - (v - mn) / rng * (h - 2) - 1:.1f}"
        for i, v in enumerate(values)
    )
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'style="vertical-align:middle;overflow:visible;">'
        f'<polyline points="{pts}" fill="none" stroke="{color}" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        f'</svg>'
    )


def _standings_table_html(summary: pd.DataFrame, points_grid: pd.DataFrame) -> str:
    """Render the championship standings as a styled HTML table with sparklines."""
    rows_html = []
    for _, row in summary.iterrows():
        drv     = str(row["Driver"])          # raw — used as a lookup key below
        pos     = int(row["FinalPosition"])
        name    = _esc(row["FullName"])
        ctor    = _esc(row["Constructor"])
        pts     = int(row["TotalPoints"])
        wins    = int(row["Wins"])
        podiums = int(row["Podiums"])
        dnfs    = int(row["DNFs"])
        consist = float(row["ConsistencyScore"])
        delta   = float(row["PointsDelta"])

        color   = TEAM_COLORS.get(drv, COLORS["text_3"])

        # Sparkline from per-round points
        spark_vals: list[float] = []
        if drv in points_grid.index:
            spark_vals = [float(v) for v in points_grid.loc[drv].values]
        spark = _sparkline_html(spark_vals, color)

        delta_color = COLORS["stay"] if delta >= 0 else COLORS["accent"]
        delta_sign  = "+" if delta >= 0 else "−"
        consist_bar = (
            f'<div style="display:inline-block;width:{int(consist*50)}px;height:4px;'
            f'background:{color};border-radius:2px;vertical-align:middle;"></div>'
        )

        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(pos, "")

        rows_html.append(
            f'<tr style="border-bottom:1px solid {COLORS["line"]};">'
            f'<td style="padding:8px 10px;font-family:JetBrains Mono,monospace;'
            f'font-size:12px;color:{COLORS["text_3"]};">{pos}</td>'
            f'<td style="padding:8px 6px;">'
            f'  <span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
            f'  background:{color};margin-right:6px;vertical-align:middle;"></span>'
            f'  <span style="font-weight:700;font-size:13px;color:#fff;">{medal}{_esc(drv)}</span>'
            f'  <span style="font-size:10px;color:{COLORS["text_3"]};margin-left:4px;">{name}</span>'
            f'</td>'
            f'<td style="padding:8px 6px;font-size:11px;color:{COLORS["text_2"]};">{ctor}</td>'
            f'<td style="padding:8px 10px;font-family:JetBrains Mono,monospace;'
            f'font-size:14px;font-weight:700;color:#fff;">{pts}</td>'
            f'<td style="padding:8px 6px;text-align:center;">{spark}</td>'
            f'<td style="padding:8px 10px;font-family:JetBrains Mono,monospace;'
            f'font-size:12px;color:{COLORS["text_2"]};">{wins}</td>'
            f'<td style="padding:8px 10px;font-family:JetBrains Mono,monospace;'
            f'font-size:12px;color:{COLORS["text_2"]};">{podiums}</td>'
            f'<td style="padding:8px 10px;font-family:JetBrains Mono,monospace;'
            f'font-size:12px;color:{COLORS["text_2"]};">{dnfs}</td>'
            f'<td style="padding:8px 10px;">'
            f'  {consist_bar}'
            f'  <span style="font-family:JetBrains Mono,monospace;font-size:10px;'
            f'  color:{COLORS["text_3"]};margin-left:4px;">{consist:.2f}</span>'
            f'</td>'
            f'<td style="padding:8px 10px;font-family:JetBrains Mono,monospace;'
            f'font-size:11px;color:{delta_color};">{delta_sign}{abs(delta):.0f}</td>'
            f'</tr>'
        )

    header = (
        f'<tr style="border-bottom:2px solid {COLORS["line"]};">'
        + "".join(
            f'<th style="padding:8px 10px;font-size:10px;letter-spacing:0.14em;'
            f'text-transform:uppercase;color:{COLORS["text_3"]};'
            f'font-family:JetBrains Mono,monospace;font-weight:700;'
            f'text-align:left;white-space:nowrap;">{h}</th>'
            for h in ["P", "Driver", "Team", "Pts", "Form", "Wins", "Pods", "DNF", "Consist", "Δ Exp"]
        )
        + "</tr>"
    )
    return (
        f'<div style="overflow-x:auto;">'
        f'<table style="width:100%;border-collapse:collapse;">'
        f'<thead>{header}</thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        f'</table></div>'
    )


def _build_points_progression(cum_df: pd.DataFrame, highlight_driver: str = "") -> go.Figure:
    """Multi-line cumulative points chart with rolling-avg overlay."""
    fig = go.Figure()
    if cum_df.empty:
        return apply_theme(fig, height=380)

    max_round = int(cum_df["Round"].max())
    drivers   = cum_df.groupby("Driver")["CumulativePoints"].max().sort_values(ascending=False).index

    for drv in drivers:
        sub   = cum_df[cum_df["Driver"] == drv].sort_values("Round")
        color = TEAM_COLORS.get(drv, COLORS["text_3"])
        is_hl = drv == highlight_driver

        fig.add_trace(go.Scatter(
            x=sub["Round"], y=sub["CumulativePoints"],
            mode="lines+markers" if is_hl else "lines",
            name=drv,
            line=dict(
                color=color,
                width=3.0 if is_hl else 1.2,
                dash="solid",
            ),
            marker=dict(size=5 if is_hl else 0, color=color),
            opacity=1.0 if is_hl else 0.45,
            customdata=sub[["RaceName", "CumulativePoints", "RollingAvg3"]].values,
            hovertemplate=(
                f"<b>{drv}</b><br>"
                "R%{x} · %{customdata[0]}<br>"
                "Cumulative: <b>%{customdata[1]:.0f} pts</b><br>"
                "3-race avg: %{customdata[2]:.1f}<extra></extra>"
            ),
        ))
        # Rolling avg overlay (dashed, same color, only for highlighted driver)
        if is_hl:
            fig.add_trace(go.Scatter(
                x=sub["Round"], y=sub["RollingAvg3"],
                mode="lines", name=f"{drv} rolling avg",
                line=dict(color=color, width=1.5, dash="dot"),
                opacity=0.7,
                hoverinfo="skip", showlegend=False,
            ))

    fig.update_layout(
        xaxis_title="Round",
        yaxis_title="Cumulative points",
        xaxis=dict(tickmode="linear", dtick=1),
        legend=dict(
            orientation="v", x=1.01, y=1,
            font=dict(family="JetBrains Mono", size=10),
        ),
    )
    return apply_theme(fig, height=380)


def _build_position_delta_heatmap(pos_grid: pd.DataFrame, race_names: dict[int, str]) -> go.Figure:
    """Driver × Race heatmap: GridPos − FinishPos (red=lost, green=gained)."""
    fig = go.Figure()
    if pos_grid.empty:
        return apply_theme(fig, height=420)

    # Sort drivers by total positions gained — ascending so the best driver
    # lands last in the list, which Plotly renders at the top of the y-axis.
    totals = pos_grid.sum(axis=1).sort_values(ascending=True)
    pos_grid = pos_grid.loc[totals.index]

    rounds = [int(c) for c in pos_grid.columns]
    x_labels = [race_names.get(r, f"R{r}") for r in rounds]
    # Shorten race names for axis
    x_short = [n.replace(" Grand Prix", "").replace(" GP", "")[:12] for n in x_labels]

    z = pos_grid.values.tolist()

    fig.add_trace(go.Heatmap(
        z=z,
        x=x_short,
        y=list(pos_grid.index),
        colorscale=_DELTA_SCALE,
        zmid=0,
        zmin=-10, zmax=10,
        text=[[f"{'+' if v > 0 else ''}{int(v)}" if not np.isnan(v) else "–"
               for v in row] for row in z],
        texttemplate="%{text}",
        textfont=dict(family="JetBrains Mono", size=9, color="rgba(255,255,255,0.7)"),
        hovertemplate="<b>%{y}</b> · %{x}<br>Positions: %{z:+.0f}<extra></extra>",
        showscale=True,
        colorbar=dict(
            title="Pos Δ", tickfont=dict(family="JetBrains Mono", size=10),
            thickness=12,
        ),
    ))
    height = max(380, len(pos_grid) * 24 + 80)
    fig.update_layout(
        xaxis=dict(
            tickfont=dict(family="JetBrains Mono", size=9),
            tickangle=-45,
        ),
        yaxis=dict(tickfont=dict(family="JetBrains Mono", size=10)),
    )
    return apply_theme(fig, height=height)


def _build_consistency_chart(summary: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart: consistency score + avg finish position per driver."""
    fig = go.Figure()
    if summary.empty:
        return apply_theme(fig, height=360)

    df = summary.sort_values("ConsistencyScore", ascending=True)
    colors = [TEAM_COLORS.get(d, COLORS["text_3"]) for d in df["Driver"]]

    fig.add_trace(go.Bar(
        x=df["ConsistencyScore"],
        y=df["Driver"],
        orientation="h",
        marker_color=colors,
        customdata=df[["AvgFinish", "AvgPositionsGained", "DNFs"]].values,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Consistency: %{x:.3f}<br>"
            "Avg finish: P%{customdata[0]:.1f}<br>"
            "Avg pos gained: %{customdata[1]:+.1f}<br>"
            "DNFs: %{customdata[2]:.0f}<extra></extra>"
        ),
        name="Consistency",
    ))
    fig.add_vline(x=0.8, line_dash="dash", line_color=COLORS["line"],
                  annotation_text="0.80", annotation_font_color=COLORS["text_3"])
    fig.update_layout(
        xaxis_title="Consistency score (higher = more consistent)",
        xaxis=dict(range=[0, 1.05]),
        yaxis_title="",
    )
    return apply_theme(fig, height=max(320, len(df) * 20 + 60))


def _build_rolling_form_chart(cum_df: pd.DataFrame, top_n: int = 6) -> go.Figure:
    """Rolling 3-race avg points for the top N drivers — shows momentum."""
    fig = go.Figure()
    if cum_df.empty:
        return apply_theme(fig, height=300)

    # Pick top N by final cumulative points
    final = cum_df.groupby("Driver")["CumulativePoints"].max().nlargest(top_n).index

    for drv in final:
        sub   = cum_df[cum_df["Driver"] == drv].sort_values("Round")
        color = TEAM_COLORS.get(drv, COLORS["text_3"])
        fig.add_trace(go.Scatter(
            x=sub["Round"], y=sub["RollingAvg3"],
            mode="lines", name=drv,
            line=dict(color=color, width=2),
            hovertemplate=(
                f"<b>{drv}</b> R%{{x}}<br>"
                "3-race avg: %{y:.1f} pts<extra></extra>"
            ),
        ))

    fig.update_layout(
        xaxis_title="Round",
        yaxis_title="3-race rolling avg (pts)",
        xaxis=dict(tickmode="linear", dtick=2),
    )
    return apply_theme(fig, height=300)


def _build_teammate_chart(tm_df: pd.DataFrame) -> go.Figure:
    """Stacked bar showing constructor battle wins per round."""
    fig = go.Figure()
    if tm_df.empty:
        return apply_theme(fig, height=260)

    ctors = tm_df["Constructor"].unique()
    # Pick a notable constructor per group — use the one with most rounds data
    top_ctors = (
        tm_df.groupby("Constructor")["Round"].count()
        .nlargest(min(4, len(ctors))).index
    )

    for ctor in top_ctors:
        sub = tm_df[tm_df["Constructor"] == ctor].sort_values("Round")
        if sub.empty:
            continue
        d1 = str(sub.iloc[0]["Driver1"])
        d2 = str(sub.iloc[0]["Driver2"])
        d1_wins = (sub["Winner"] == d1).cumsum()
        d2_wins = (sub["Winner"] == d2).cumsum()

        fig.add_trace(go.Scatter(
            x=sub["Round"], y=d1_wins,
            name=f"{d1} ({ctor[:6]})",
            mode="lines",
            line=dict(color=TEAM_COLORS.get(d1, COLORS["accent"]), width=2),
            hovertemplate=f"<b>{d1}</b> R%{{x}}: %{{y}} team wins<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=sub["Round"], y=d2_wins,
            name=f"{d2} ({ctor[:6]})",
            mode="lines",
            line=dict(color=TEAM_COLORS.get(d2, COLORS["inter"]), width=2, dash="dot"),
            hovertemplate=f"<b>{d2}</b> R%{{x}}: %{{y}} team wins<extra></extra>",
        ))

    fig.update_layout(
        xaxis_title="Round",
        yaxis_title="Cumulative team battle wins",
    )
    return apply_theme(fig, height=260)


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    season = state.get("season", 2024)
    driver = state.get("driver", "All")

    # ── Load data ──────────────────────────────────────────────────────────
    @st.cache_data(show_spinner=False, ttl=3600)
    def _load(yr: int):
        raw    = load_season_results(yr)
        races  = race_results_only(raw)
        return raw, races

    with st.spinner(f"Loading {season} season data…"):
        raw_df, races_df = _load(season)

    if races_df.empty:
        empty_state(
            icon="◎",
            heading=f"No season data for {season}",
            hint="Run: python scripts/precache_season.py --season " + str(season),
            action="The script fetches results from Ergast (~15s per season)",
        )
        return

    total_rounds = int(races_df["Round"].max())
    total_drivers = races_df["Driver"].nunique()

    # ── Compute derived data (cached per season) ──────────────────────────
    def _build_all():
        cum   = compute_cumulative_standings(races_df)
        summ  = compute_final_summary(races_df)
        tm    = compute_teammate_delta(races_df)
        pg    = build_points_grid(races_df)
        pdg   = build_position_delta_grid(races_df)
        return cum, summ, tm, pg, pdg

    cum_df, summary_df, teammate_df, points_grid, pos_delta_grid = cached_value(
        f"season_standings_{season}",
        _build_all,
    )

    # Race name lookup for heatmap axis labels
    race_names: dict[int, str] = (
        races_df.drop_duplicates("Round")
        .set_index("Round")["RaceName"]
        .to_dict()
    )

    # ── Season-level KPIs ─────────────────────────────────────────────────
    leader_row = summary_df.iloc[0] if not summary_df.empty else None
    second_row = summary_df.iloc[1] if len(summary_df) > 1 else None
    leader_pts = int(leader_row["TotalPoints"]) if leader_row is not None else 0
    leader_drv = str(leader_row["Driver"]) if leader_row is not None else "–"
    gap_1_2    = (
        int(leader_row["TotalPoints"] - second_row["TotalPoints"])
        if leader_row is not None and second_row is not None else 0
    )
    max_possible = total_rounds * 26  # 25 + fastest lap
    title_still_on = leader_pts < max_possible

    # Driver-specific context
    drv_row = (
        summary_df[summary_df["Driver"] == driver].iloc[0]
        if driver != "All" and not summary_df[summary_df["Driver"] == driver].empty
        else None
    )

    kpi_cards = [
        dict(
            label="Championship Leader",
            value=leader_drv,
            unit=f"{leader_pts} pts",
            foot_left=f"Gap to P2: {gap_1_2} pts",
            foot_right=f"{total_rounds} rounds",
            tone="accent",
        ),
        dict(
            label="Season Rounds",
            value=str(total_rounds),
            unit="completed",
            foot_left=f"{total_drivers} drivers",
        ),
    ]

    if drv_row is not None:
        drv_pts  = int(drv_row["TotalPoints"])
        drv_pos  = int(drv_row["FinalPosition"])
        gap_lead = leader_pts - drv_pts
        kpi_cards += [
            dict(
                label=f"{driver} Standing",
                value=f"P{drv_pos}",
                unit=f"{drv_pts} pts",
                foot_left=f"−{gap_lead} to leader" if gap_lead > 0 else "Leader",
                foot_right=f"Wins {int(drv_row['Wins'])} · Pods {int(drv_row['Podiums'])}",
                tone="accent" if drv_pos == 1 else "default",
            ),
            dict(
                label="Consistency",
                value=f"{float(drv_row['ConsistencyScore']):.2f}",
                unit="score",
                foot_left=f"Avg P{float(drv_row['AvgFinish']):.1f}",
                foot_right=f"Δ expected {float(drv_row['PointsDelta']):+.0f} pts",
            ),
        ]

    kpi_row(kpi_cards)

    # ── Championship standings table ──────────────────────────────────────
    # Sort control — reorders rows while the "P" column keeps each driver's
    # actual championship position (it reads FinalPosition, not row order).
    sort_label = st.selectbox(
        "Sort standings by",
        list(_STANDINGS_SORTS.keys()),
        index=0,
        key=f"standings_sort_{season}",
    )
    sort_col, ascending = _STANDINGS_SORTS[sort_label]
    summary_sorted = (
        summary_df.sort_values(sort_col, ascending=ascending, kind="stable")
        if sort_col in summary_df.columns else summary_df
    )

    section_card_open(
        "Championship Standings",
        f"{season} · {total_rounds} rounds · sorted by {sort_label.lower()}",
    )
    table_html = _standings_table_html(summary_sorted, points_grid)
    st.markdown(table_html, unsafe_allow_html=True)
    st.caption(
        "Form = per-round points sparkline · Consist = 1 − (σ finish pos / 19) · "
        "Δ Exp = actual minus grid-position expected points"
    )
    section_card_close()

    # ── Points progression + rolling form ─────────────────────────────────
    col_a, col_b = st.columns([3, 2])
    with col_a:
        section_card_open(
            "Points Progression",
            f"Cumulative · dashed = 3-race rolling avg for {driver if driver != 'All' else 'no driver selected'}",
        )
        fig_prog = cached_value(
            f"season_progression_{season}_{driver}",
            lambda: _build_points_progression(cum_df, highlight_driver=driver),
        )
        st.plotly_chart(fig_prog, use_container_width=True, config=_PLOTLY_CFG)
        section_card_close()

    with col_b:
        section_card_open(
            "Momentum — Top 6 Form",
            "3-race rolling average · shows peaks and troughs",
        )
        fig_form = cached_value(
            f"season_rolling_{season}",
            lambda: _build_rolling_form_chart(cum_df, top_n=6),
        )
        st.plotly_chart(fig_form, use_container_width=True, config=_PLOTLY_CFG)
        section_card_close()

    # ── Finish vs Grid heatmap ─────────────────────────────────────────────
    section_card_open(
        "Race Performance — Grid vs Finish",
        "Positions gained (teal) or lost (red) each race · sorted by season total",
    )
    fig_heat = cached_value(
        f"season_delta_heatmap_{season}",
        lambda: _build_position_delta_heatmap(pos_delta_grid, race_names),
    )
    st.plotly_chart(fig_heat, use_container_width=True, config=_PLOTLY_CFG)
    st.caption(
        "Each cell = GridPosition − FinishPosition. Teal = gained places, red = lost places. "
        "Blank = DNS/DSQ. Best position-gainers at top, worst at bottom."
    )
    section_card_close()

    # ── Consistency + teammate battle ─────────────────────────────────────
    col_c, col_d = st.columns(2)
    with col_c:
        section_card_open(
            "Driver Consistency",
            "Finish position variance · higher bar = more consistent season",
        )
        fig_consist = cached_value(
            f"season_consistency_{season}",
            lambda: _build_consistency_chart(summary_df),
        )
        st.plotly_chart(fig_consist, use_container_width=True, config=_PLOTLY_CFG)
        section_card_close()

    with col_d:
        section_card_open(
            "Teammate Battle",
            "Cumulative wins within each constructor pairing",
        )
        if not teammate_df.empty:
            fig_tm = cached_value(
                f"season_teammate_{season}",
                lambda: _build_teammate_chart(teammate_df),
            )
            st.plotly_chart(fig_tm, use_container_width=True, config=_PLOTLY_CFG)
        else:
            st.info("No teammate data available.")
        section_card_close()

    # ── Sprint results (if any) ───────────────────────────────────────────
    sprint_df = raw_df[raw_df["SessionType"] == "Sprint"] if not raw_df.empty else pd.DataFrame()
    if not sprint_df.empty:
        with st.expander(f"Sprint results — {sprint_df['Round'].nunique()} sprint weekends", expanded=False):
            section_card_open("Sprint Points", "Points scored in sprint races only")
            sprint_summary = (
                sprint_df.groupby(["Driver", "Constructor"])["Points"]
                .sum().reset_index()
                .sort_values("Points", ascending=False)
                .rename(columns={"Points": "SprintPoints"})
            )
            st.dataframe(
                sprint_summary.style.format({"SprintPoints": "{:.0f}"}),
                use_container_width=True,
                hide_index=True,
            )
            section_card_close()
