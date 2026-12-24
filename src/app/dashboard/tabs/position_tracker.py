"""Tab — Race Position Tracker."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..components import cached_figure, kpi_row, section_card_close, section_card_open, safe_warn
from ..session import SessionData
from ..theme import COLORS, apply_theme, driver_colors, empty_fig


# Fallback palette for drivers without a known team
_DRIVER_PALETTE = [
    "#00D2BE", "#FF8000", "#0090FF", "#006F62", "#B6BABD",
    "#FF87BC", "#64C4FF", "#FFF500", "#2293D1", "#358C75",
    "#FFFFFF", "#3671C6", "#F596C8", "#5E8FAA", "#C52F32",
]


def _position_chart(laps: pd.DataFrame, drivers: list[str]) -> go.Figure:
    fig = go.Figure()
    _fallback = list(_DRIVER_PALETTE)
    palette = driver_colors(laps)
    for i, drv in enumerate(drivers):
        sub = laps[laps["Driver"] == drv].dropna(subset=["Position"]).sort_values("LapNumber")
        if sub.empty:
            continue
        color = palette.get(drv, _fallback[i % len(_fallback)])
        fig.add_trace(go.Scatter(
            x=sub["LapNumber"],
            y=sub["Position"],
            mode="lines+markers",
            name=drv,
            line=dict(color=color, width=2),
            marker=dict(size=3, color=color),
            hovertemplate=f"<b>{drv}</b> L%{{x}}<br>P%{{y}}<extra></extra>",
        ))
    fig.update_layout(
        xaxis_title="Lap",
        yaxis_title="Position",
        yaxis=dict(autorange="reversed", dtick=1),
        legend=dict(
            orientation="v", x=1.02, y=1,
            font=dict(family="JetBrains Mono", size=10),
        ),
    )
    return apply_theme(fig, height=420)


def _gains_chart(laps: pd.DataFrame, drivers: list[str]) -> go.Figure:
    """Bar chart of net position gain/loss (start vs finish)."""
    rows = []
    for drv in drivers:
        sub = laps[laps["Driver"] == drv].dropna(subset=["Position"]).sort_values("LapNumber")
        if len(sub) < 2:
            continue
        start = int(sub.iloc[0]["Position"])
        finish = int(sub.iloc[-1]["Position"])
        gain = start - finish  # positive = moved forward
        rows.append({"Driver": drv, "Start": start, "Finish": finish, "Gain": gain})

    if not rows:
        return empty_fig(height=280)

    df = pd.DataFrame(rows).sort_values("Gain", ascending=False)
    # Use team colors; alpha-tint losers to signal direction without losing identity.
    palette = driver_colors(laps)
    bar_colors = [
        palette.get(drv, COLORS["stay"] if g >= 0 else COLORS["accent"])
        for drv, g in zip(df["Driver"], df["Gain"])
    ]

    fig = go.Figure(go.Bar(
        x=df["Driver"],
        y=df["Gain"],
        marker_color=bar_colors,
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Net: %{customdata[0]:+d} pos<br>"
            "Started: P%{customdata[1]} → P%{customdata[2]}<extra></extra>"
        ),
        customdata=df[["Gain", "Start", "Finish"]].values,
    ))
    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["line"], line_width=1)
    fig.update_layout(xaxis_title="Driver", yaxis_title="Positions gained (↑ better)")
    return apply_theme(fig, height=280)


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    laps    = data.all_laps
    drivers = data.drivers

    if "Position" not in laps.columns:
        st.info("Position data not available for this session.")
        return

    pos_laps = laps.dropna(subset=["Position"])
    if pos_laps.empty:
        st.info("Position data not available for this session.")
        return

    # ── KPIs ──────────────────────────────────────────────────────────────────
    # Official classification when we have it: a retired car keeps the position
    # it held on its last lap, so lap data alone gives duplicate finishers.
    official = data.results.set_index("Driver") if not data.results.empty else None

    def _final_pos(drv: str) -> int | None:
        if official is not None and drv in official.index and pd.notna(official.at[drv, "Position"]):
            return int(official.at[drv, "Position"])
        sub = pos_laps[pos_laps["Driver"] == drv].sort_values("LapNumber")
        return int(sub.iloc[-1]["Position"]) if not sub.empty else None

    def _start_pos(drv: str) -> int | None:
        if official is not None and drv in official.index and official.at[drv, "GridPosition"] > 0:
            return int(official.at[drv, "GridPosition"])
        sub = pos_laps[pos_laps["Driver"] == drv].sort_values("LapNumber")
        return int(sub.iloc[0]["Position"]) if not sub.empty else None

    # biggest gainer
    gains = {
        drv: (_start_pos(drv) or 0) - (_final_pos(drv) or 0)
        for drv in drivers
    }
    top_gainer = max(gains, key=gains.get) if gains else "–"
    top_gain   = gains.get(top_gainer, 0)

    leader_sub = pos_laps[pos_laps["Position"] == 1].sort_values("LapNumber")
    leader_changes = (
        leader_sub["Driver"].ne(leader_sub["Driver"].shift()).sum()
        if not leader_sub.empty else 0
    )
    laps_led = leader_sub.groupby("Driver")["LapNumber"].count().to_dict()
    most_laps_led_drv = max(laps_led, key=laps_led.get) if laps_led else "–"
    most_laps_led_n   = laps_led.get(most_laps_led_drv, 0)

    winner_sub = pos_laps[pos_laps["Position"] == 1].sort_values("LapNumber")
    winner = winner_sub.iloc[-1]["Driver"] if not winner_sub.empty else "–"
    if official is not None and (official["Position"] == 1).any():
        winner = official.index[official["Position"] == 1][0]
    kpi_row([
        dict(label="Race Winner", value=winner, unit="P1 finish", foot_left="final lap"),
        dict(label="Biggest Gainer", value=top_gainer, unit="positions",
             foot_left=f"+{top_gain}" if top_gain > 0 else str(top_gain),
             foot_right="net change"),
        dict(label="Lead Changes", value=str(int(leader_changes)),
             foot_left="times P1 changed"),
        dict(label="Most Laps Led", value=most_laps_led_drv, unit="laps",
             foot_left=str(most_laps_led_n), foot_right="in front"),
    ])

    # ── Driver filter — default to top 10 finishers in order ─────────────────
    final_pos = (
        pos_laps.sort_values("LapNumber")
        .groupby("Driver")["Position"]
        .last()
        .sort_values()
    )
    ranked_drivers = [d for d in final_pos.index if d in drivers]
    unranked = [d for d in drivers if d not in ranked_drivers]
    all_ordered = ranked_drivers + unranked

    selected = st.multiselect(
        "Highlight drivers",
        options=all_ordered,
        default=all_ordered[:10],
        key="pos_tracker_drivers",
        help="Select which drivers to display on the position chart",
    )
    if not selected:
        selected = drivers

    season = state.get("season")
    gp = state.get("gp")
    sel_key = "_".join(selected)

    # ── Position chart ────────────────────────────────────────────────────────
    section_card_open("Race Position", "Position by lap · lower is better")
    try:
        fig_pos = cached_figure(
            f"pos_chart_{season}_{gp}_{sel_key}",
            lambda: _position_chart(pos_laps, selected),
        )
        st.plotly_chart(fig_pos, use_container_width=True, config={"displayModeBar": False})
    except (KeyError, ValueError) as e:
        safe_warn("Chart error", e)
    section_card_close()

    # ── Gains + summary table ─────────────────────────────────────────────────
    col_a, col_b = st.columns([1, 1])
    with col_a:
        section_card_open("Net Position Change", "Start vs finish · color = team")
        try:
            fig_gain = cached_figure(
                f"pos_gain_{season}_{gp}_{sel_key}",
                lambda: _gains_chart(pos_laps, selected),
            )
            st.plotly_chart(fig_gain, use_container_width=True, config={"displayModeBar": False})
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()

    with col_b:
        section_card_open("Finishing Order", "Final classified positions")
        try:
            rows = []
            for drv in drivers:
                fp = _final_pos(drv)
                sp = _start_pos(drv)
                if fp is None:
                    continue
                gain = (sp or fp) - fp
                rows.append({"Pos": fp, "Driver": drv,
                             "Start": sp, "Gain": gain})
            if rows:
                summary = (
                    pd.DataFrame(rows)
                    .sort_values("Pos")
                    .reset_index(drop=True)
                )
                st.dataframe(summary, use_container_width=True, hide_index=True)
        except (KeyError, ValueError) as e:
            safe_warn("Table error", e)
        section_card_close()
