"""Tab 00 — Race Overview."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ..components import cached_figure, kpi_row, safe_warn, section_card_close, section_card_open
from ..session import SessionData
from ..theme import COLORS, COMPOUND_COLOR, apply_theme, compound_pattern, empty_fig, hex_to_rgba
from ._helpers import fmt_lap
from ._metrics import avg_pit_lap as _avg_pit_lap
from ._metrics import driver_pits as _driver_pits
from ._metrics import total_pits as _total_pits


@st.cache_data(show_spinner=False, ttl=86400)
def _cached_race_laps(year: int, gp: str) -> pd.DataFrame:
    """Minimal lap table for overview comparisons (same GP, different season)."""
    try:
        from src.data.fetcher import get_laps, load_race_session, normalize_laps

        session = load_race_session(year, gp)
        laps = get_laps(session)
        return normalize_laps(laps)
    except (FileNotFoundError, KeyError, OSError, RuntimeError, ValueError) as exc:
        import logging as _log
        _log.getLogger(__name__).warning(
            "Comparison race load failed for %s %s: %s", year, gp, exc,
        )
        return pd.DataFrame()


# ── helpers ──────────────────────────────────────────────────────────────────

def _pace_heatmap(laps: pd.DataFrame) -> go.Figure:
    """Driver × Lap pace heatmap (lap time normalised to field median per lap)."""
    if "LapTimeSeconds" not in laps.columns or laps.empty:
        return empty_fig("No lap-time data for this race", height=340)

    # Use representative green laps only: pit in/out laps and the opening lap
    # are not "pace" and otherwise saturate cells. Consistent with the Overview
    # "race pace median" KPI, which already excludes non-representative laps.
    rep = laps.dropna(subset=["LapTimeSeconds", "Driver", "LapNumber"]).copy()
    for _pc in ("PitInTime", "PitInTimeSeconds", "PitOutTime", "PitOutTimeSeconds"):
        if _pc in rep.columns:
            rep = rep[rep[_pc].isna()]
    rep = rep[rep["LapNumber"] > 1]
    if rep.empty:  # fall back to all timed laps if the filter removed everything
        rep = laps.dropna(subset=["LapTimeSeconds", "Driver", "LapNumber"])

    pivot = rep.pivot_table(index="Driver", columns="LapNumber",
                            values="LapTimeSeconds", aggfunc="median")
    field_median = pivot.median(axis=0)
    delta = pivot.subtract(field_median, axis=1)

    # Clip to ±5s so a single outlier lap doesn't wash out the whole scale.
    # Use the 95th percentile of absolute values as the symmetric cap.
    abs_vals = delta.abs().values.flatten()
    cap = float(np.nanpercentile(abs_vals[abs_vals > 0], 95)) if (abs_vals > 0).any() else 5.0
    cap = min(max(cap, 1.5), 5.0)
    delta = delta.clip(lower=-cap, upper=cap)

    # Drop lap columns where fewer than 25% of drivers have data.
    # These are red-flag / formation lap periods with no real timing.
    coverage = delta.notna().mean(axis=0)
    delta = delta.loc[:, coverage >= 0.25]

    # Order drivers by final race position (P1 at top).
    laps_order = sorted(delta.columns.tolist())
    if "Position" in laps.columns:
        final_pos = (
            laps.dropna(subset=["Position"])
            .sort_values("LapNumber")
            .groupby("Driver")["Position"]
            .last()
            .sort_values()
        )
        drivers_order = [d for d in final_pos.index if d in delta.index]
        drivers_order += [d for d in delta.index if d not in drivers_order]
    else:
        drivers_order = sorted(delta.index.tolist())
    z_delta = delta.reindex(index=drivers_order, columns=laps_order)
    z_pace = z_delta.values
    # Flip only the color driver so faster laps (negative delta) render green
    # while placing green on the top side of the colorbar as requested.
    z_color = -z_pace

    fig = go.Figure()

    # Heatmap: pace delta, NaN on pit laps (shows as background — clean gap)
    fig.add_trace(go.Heatmap(
        z=z_color,
        x=laps_order,
        y=drivers_order,
        colorscale=[
            [0.0,  COLORS["accent"]],
            [0.42, hex_to_rgba(COLORS["accent"], 0.08)],
            [0.5,  "rgba(30,30,30,0.0)"],
            [0.58, hex_to_rgba(COLORS["stay"], 0.08)],
            [1.0,  COLORS["stay"]],
        ],
        zmin=-cap, zmax=cap,
        colorbar=dict(
            title=f"Δ median (s) · ±{cap:.1f}",
            thickness=12,
            tickvals=[-cap, -cap / 2, 0, cap / 2, cap],
            ticktext=[f"+{cap:.1f}", f"+{cap/2:.1f}", "0", f"−{cap/2:.1f}", f"−{cap:.1f}"],
            tickfont=dict(family="JetBrains Mono", size=9),
        ),
        customdata=z_pace,
        hovertemplate="<b>%{y}</b> Lap %{x}<br>Δ median: %{customdata:.2f}s<extra></extra>",
    ))

    fig.update_layout(
        xaxis_title="Lap",
        yaxis_title="",
        yaxis=dict(
            categoryorder="array",
            categoryarray=drivers_order,
            autorange="reversed",
        ),
        dragmode=False,
        legend=dict(
            orientation="h",
            x=0, y=1.04,
            font=dict(family="JetBrains Mono", size=10),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return apply_theme(fig, height=max(340, len(drivers_order) * 24 + 80))


def _fastest_delta_df(laps: pd.DataFrame) -> pd.DataFrame:
    if "LapTimeSeconds" not in laps.columns or laps.empty:
        return pd.DataFrame()
    base_cols = ["Driver", "LapTimeSeconds"]
    if "Compound" in laps.columns:
        base_cols.append("Compound")
    # Best lap per driver across the FULL grid (definition of session best uses
    # every driver, not the first 20). Display cap is applied after Δ is set.
    per_driver_best = (
        laps.dropna(subset=["LapTimeSeconds", "Driver"])
        .sort_values("LapTimeSeconds")
        .drop_duplicates("Driver")[base_cols]
        .copy()
    )
    if per_driver_best.empty:
        return per_driver_best
    session_best = float(per_driver_best["LapTimeSeconds"].min())
    per_driver_best["Delta"] = per_driver_best["LapTimeSeconds"] - session_best
    fastest = per_driver_best.sort_values("Delta").head(20)
    return fastest.sort_values("Delta", ascending=False)


def _fastest_delta_single_figure(fastest: pd.DataFrame) -> go.Figure:
    if fastest.empty:
        return empty_fig(height=300)
    colors = [
        COMPOUND_COLOR.get(c, COLORS["text_3"])
        for c in fastest.get("Compound", pd.Series([""] * len(fastest)))
    ]
    patterns = [
        compound_pattern(c)
        for c in fastest.get("Compound", pd.Series([""] * len(fastest)))
    ]
    fig = go.Figure(go.Bar(
        x=fastest["Delta"],
        y=fastest["Driver"],
        orientation="h",
        marker=dict(color=colors,
                    pattern=dict(shape=patterns, fgopacity=0.35, size=6, solidity=0.30)),
        text=fastest["Delta"].map(lambda v: f"+{v:.3f}s"),
        textposition="outside",
        customdata=fastest["LapTimeSeconds"].values,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Best lap: %{customdata:.3f}s<br>"
            "Δ to session best: %{x:.3f}s<extra></extra>"
        ),
    ))
    fig.update_layout(
        xaxis_title="Δ to session best (s)",
        yaxis_title="",
        yaxis=dict(categoryorder="array", categoryarray=fastest["Driver"].tolist()),
        xaxis=dict(range=[0, max(0.1, float(fastest["Delta"].max()) * 1.15)]),
        yaxis_showgrid=False,
        xaxis_showgrid=True,
    )
    fig = apply_theme(fig, height=max(280, len(fastest) * 18 + 70))
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    fig.update_yaxes(showgrid=False)
    return fig


def _fastest_delta_ladder(laps: pd.DataFrame) -> go.Figure:
    return _fastest_delta_single_figure(_fastest_delta_df(laps))


def _fastest_delta_compare_figure(laps_by_year: dict[int, pd.DataFrame]) -> go.Figure:
    """Side-by-side ladders: one column per season (shared x-scale)."""
    years = sorted(laps_by_year.keys(), reverse=True)
    n = len(years)
    if n == 1:
        return _fastest_delta_single_figure(_fastest_delta_df(laps_by_year[years[0]]))

    titles = [str(y) for y in years]
    fig = make_subplots(
        rows=1,
        cols=n,
        subplot_titles=titles,
        horizontal_spacing=0.04,
        shared_xaxes=True,
    )
    xmax = 0.1
    for i, year in enumerate(years):
        fd = _fastest_delta_df(laps_by_year[year])
        if fd.empty:
            continue
        xmax = max(xmax, float(fd["Delta"].max()) * 1.15)
        colors = [
            COMPOUND_COLOR.get(c, COLORS["text_3"])
            for c in fd.get("Compound", pd.Series([""] * len(fd)))
        ]
        patterns = [
            compound_pattern(c)
            for c in fd.get("Compound", pd.Series([""] * len(fd)))
        ]
        fig.add_trace(
            go.Bar(
                x=fd["Delta"],
                y=fd["Driver"],
                orientation="h",
                marker=dict(color=colors,
                            pattern=dict(shape=patterns, fgopacity=0.35, size=6, solidity=0.30)),
                text=fd["Delta"].map(lambda v: f"+{v:.3f}s"),
                textposition="outside",
                customdata=fd["LapTimeSeconds"].values,
                hovertemplate=(
                    f"<b>%{{y}}</b> ({year})<br>"
                    "Best lap: %{customdata:.3f}s<br>"
                    "Δ to session best: %{x:.3f}s<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=i + 1,
        )
        fig.update_yaxes(categoryorder="array", categoryarray=fd["Driver"].tolist(), row=1, col=i + 1)

    fig.update_xaxes(range=[0, xmax], showgrid=True, gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(title_text="Δ to session best (s)", row=1, col=n)
    h = max(300, 70 + 18 * 20)
    fig = apply_theme(fig, height=h)
    return fig


def _stint_agg_by_compound(laps: pd.DataFrame) -> pd.DataFrame:
    if "Stint" not in laps.columns or "Compound" not in laps.columns:
        return pd.DataFrame()
    return (
        laps.groupby(["Driver", "Stint", "Compound"])
        .size().reset_index(name="Laps")
        .groupby("Compound")["Laps"]
        .agg(Stints="count", AvgLength="mean", MaxLength="max")
        .reset_index()
        .sort_values("AvgLength", ascending=True)
    )


def _stint_bar_single(stint_data: pd.DataFrame) -> go.Figure:
    if stint_data.empty:
        return empty_fig(height=220)
    bar_colors = [COMPOUND_COLOR.get(c, COLORS["text_3"]) for c in stint_data["Compound"]]
    bar_patterns = [compound_pattern(c) for c in stint_data["Compound"]]
    fig = go.Figure(go.Bar(
        x=stint_data["AvgLength"],
        y=stint_data["Compound"],
        orientation="h",
        marker=dict(color=bar_colors,
                    pattern=dict(shape=bar_patterns, fgopacity=0.35, size=6, solidity=0.30)),
        text=stint_data["AvgLength"].round(1).astype(str) + " laps",
        textposition="outside",
        textfont=dict(family="JetBrains Mono", size=11, color=COLORS["text_2"]),
        customdata=stint_data[["Stints", "MaxLength"]].values,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Avg stint: %{x:.1f} laps<br>"
            "Stints run: %{customdata[0]}<br>"
            "Longest: %{customdata[1]:.0f} laps<extra></extra>"
        ),
    ))
    fig.update_layout(
        xaxis_title="Average laps per stint",
        yaxis_title="",
        xaxis=dict(range=[0, stint_data["AvgLength"].max() * 1.25]),
        yaxis=dict(showgrid=False),
    )
    fig = apply_theme(fig, height=220)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    fig.update_yaxes(showgrid=False)
    fig.update_traces(
        textfont=dict(family="JetBrains Mono", size=12, color=COLORS["text"]),
        marker_line_width=0,
    )
    return fig


def _stint_bar_compare(laps_by_year: dict[int, pd.DataFrame]) -> go.Figure:
    """Dot/lollipop comparison: compound rows with one dot per season."""
    years = sorted(laps_by_year.keys(), reverse=True)
    compounds = ["SOFT", "MEDIUM", "HARD"]
    fig = go.Figure()
    if len(years) == 1:
        return _stint_bar_single(_stint_agg_by_compound(laps_by_year[years[0]]))

    season_palette = [
        COLORS["accent"],
        "#F4EA2A",
        "#52D1FF",
        "#B784F7",
        "#4DD599",
        "#FF8A65",
    ]
    all_x: list[float] = []
    for i, year in enumerate(years):
        agg = _stint_agg_by_compound(laps_by_year[year])
        xv: list[float] = []
        cd_stints: list[float] = []
        cd_max: list[float] = []
        for c in compounds:
            row = agg[agg["Compound"] == c] if not agg.empty else pd.DataFrame()
            if row.empty:
                xv.append(0.0)
                cd_stints.append(0.0)
                cd_max.append(0.0)
            else:
                xv.append(float(row["AvgLength"].iloc[0]))
                cd_stints.append(float(row["Stints"].iloc[0]))
                cd_max.append(float(row["MaxLength"].iloc[0]))
        all_x.extend(v for v in xv if v > 0)
        year_color = season_palette[i % len(season_palette)]
        stem_x: list[float | None] = []
        stem_y: list[str | None] = []
        for c, v in zip(compounds, xv):
            if v <= 0:
                continue
            stem_x.extend([0.0, v, None])
            stem_y.extend([c, c, None])
        if stem_x:
            fig.add_trace(
                go.Scatter(
                    x=stem_x,
                    y=stem_y,
                    mode="lines",
                    line=dict(color=hex_to_rgba(year_color, 0.30), width=2),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        fig.add_trace(
            go.Scatter(
                name=str(year),
                x=[v if v > 0 else None for v in xv],
                y=compounds,
                mode="markers",
                marker=dict(
                    color=year_color,
                    size=10,
                    line=dict(color=COLORS["bg"], width=1.2),
                ),
                customdata=np.column_stack([cd_stints, cd_max]),
                hovertemplate=(
                    "<b>%{y}</b> · " + str(year) + "<br>"
                    "Avg stint: %{x:.1f} laps<br>"
                    "Stints run: %{customdata[0]:.0f}<br>"
                    "Longest: %{customdata[1]:.0f} laps<extra></extra>"
                ),
            )
        )
    xmax = max(5.0, max(all_x) * 1.25) if all_x else 25.0
    fig.update_layout(
        xaxis_title="Average laps per stint",
        yaxis_title="",
        xaxis=dict(range=[0, xmax]),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=compounds),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig = apply_theme(fig, height=260)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    fig.update_yaxes(showgrid=False)
    return fig


# ── renderer ─────────────────────────────────────────────────────────────────

def _best_lap(laps: pd.DataFrame) -> float | None:
    times = laps["LapTimeSeconds"] if "LapTimeSeconds" in laps.columns else pd.Series(dtype=float)
    return float(times.min()) if times.notna().any() else None


def _race_pace(laps: pd.DataFrame, best: float | None) -> float | None:
    """Median lap, without the in-laps, out-laps and safety car laps that would push it up by 10 to 15 s."""
    if best is None:
        return None
    return float(laps.loc[laps["LapTimeSeconds"] <= best * 1.12, "LapTimeSeconds"].median())


def _finish_position(data: SessionData, laps: pd.DataFrame, driver: str) -> str:
    """The official result, or the last position on track when there is none."""
    official = data.results[data.results["Driver"] == driver]["Position"].dropna() if not data.results.empty else pd.Series(dtype=float)
    running = laps["Position"].dropna() if "Position" in laps.columns else pd.Series(dtype=float)
    if len(official):
        return f"P{int(official.iloc[0])}"
    return f"P{int(running.iloc[-1])}" if len(running) else "–"


def _tyre_age(laps: pd.DataFrame) -> str:
    column = next((c for c in ("TyreLife", "TyreAge") if c in laps.columns), None)
    ages = laps[column].dropna() if column else pd.Series(dtype=float)
    return f"{int(ages.iloc[-1])} laps" if len(ages) else "–"


def _neutral_kpi(data: SessionData) -> dict:
    sc = f"SC: {len(data.sc_laps)}L" if data.sc_laps else "No SC"
    vsc = f" · VSC: {len(data.vsc_laps)}L" if data.vsc_laps else ""
    return {"text": sc + vsc, "tone": "accent" if data.sc_active or data.vsc_active else "default"}


def _driver_kpis(data: SessionData, driver: str) -> list[dict]:
    laps = data.laps[data.laps["Driver"] == driver].sort_values("LapNumber")
    best, field_best, avg_pit = _best_lap(laps), _best_lap(data.laps), _avg_pit_lap(data.all_laps)
    neutral = _neutral_kpi(data)
    return [
        dict(label="Fastest Lap", value=fmt_lap(best) if best else "–",
             delta=f"{best - field_best:+.3f}s" if best and field_best else "", invert_delta=True,
             foot_left=driver, foot_right=f"field: {fmt_lap(field_best)}" if field_best else ""),
        dict(label="Pit Stops", value=str(_driver_pits(data.all_laps, driver)),
             foot_left=f"field total: {_total_pits(data.all_laps)}", foot_right=f"avg L{avg_pit:.0f}" if avg_pit else ""),
        dict(label="Finish Position", value=_finish_position(data, laps, driver),
             foot_left=f"{len(data.drivers)} starters", foot_right="final"),
        dict(label="Last Tyre Age", value=_tyre_age(laps), foot_left=neutral["text"], tone=neutral["tone"]),
    ]


def _race_kpis(data: SessionData) -> list[dict]:
    laps, best = data.laps, _best_lap(data.laps)
    pace, neutral = _race_pace(laps, best), _neutral_kpi(data)
    return [
        dict(label="Fastest Lap", value=fmt_lap(best) if best else "–",
             delta=f"{best - pace:+.3f}s" if best and pace else "", invert_delta=True,
             foot_left=laps.loc[laps["LapTimeSeconds"].idxmin(), "Driver"] if best else "–", foot_right="vs race pace median"),
        dict(label="Starters", value=str(len(data.drivers)), foot_left="field size", foot_right="race grid"),
        dict(label="Race Distance", value=str(data.total_laps), unit="laps", foot_left="full distance"),
        dict(label="Safety Car", value=neutral["text"], foot_left="flag periods", tone=neutral["tone"]),
    ]


def _chart(key: str, build, **config) -> None:
    try:
        st.plotly_chart(cached_figure(key, build), width="stretch", config={"displayModeBar": False, **config})
    except (KeyError, ValueError) as e:
        safe_warn("Chart error", e)


def _pick_years(season: int, gp: str) -> list[int]:
    """Past seasons to compare with, four at most."""
    chosen = []
    with st.expander("Compare these charts with past seasons (same Grand Prix)", expanded=False):
        st.caption("Pick up to 4 years. Extra selections are ignored to keep charts readable.")
        columns = st.columns(6)
        for i, year in enumerate(range(season - 1, 2017, -1)):
            with columns[i % 6]:
                if st.checkbox(str(year), key=f"overview_yoy_chk_{season}_{gp}_{year}"):
                    chosen.append(year)
    if len(chosen) > 4:
        st.caption("Showing the first 4 selected years only.")
    return chosen[:4]


def _laps_by_year(laps: pd.DataFrame, season: int, gp: str) -> dict[int, pd.DataFrame]:
    past = {year: _cached_race_laps(year, gp) for year in _pick_years(season, gp)}
    missing = sorted(year for year, found in past.items() if found is None or found.empty)
    if missing:
        st.caption("Could not load comparison session(s): " + ", ".join(map(str, missing)))
    return {season: laps, **{year: found for year, found in past.items() if year not in missing}}


def _fastest_laps_card(laps: pd.DataFrame, by_year: dict[int, pd.DataFrame], key: str) -> None:
    if len(by_year) > 1:
        section_card_open("Fastest Lap Delta Ladder",
                          "One best lap per driver · Δ to each season’s session best · columns = season")
        _chart(f"ladder_yoy_{key}", lambda: _fastest_delta_compare_figure(dict(by_year)))
    else:
        section_card_open("Fastest Lap Delta Ladder", "One best lap per driver · bars show Δ to session best")
        _chart(f"ladder_{key}", lambda: _fastest_delta_ladder(laps))
    section_card_close()


def _stints_card(laps: pd.DataFrame, by_year: dict[int, pd.DataFrame], key: str) -> None:
    if len(by_year) > 1:
        section_card_open("Avg Stint Length by Compound", "Dot/lollipop by season · laps per stint · field aggregate")
        _chart(f"stint_yoy_{key}", lambda: _stint_bar_compare(dict(by_year)))
    else:
        section_card_open("Avg Stint Length by Compound", "Laps per stint · across all drivers")
        if "Stint" in laps.columns and "Compound" in laps.columns:
            _chart(f"stint_{key}", lambda: _stint_bar_single(_stint_agg_by_compound(laps)))
        else:
            st.info("Stint data not available for this session.")
    section_card_close()


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    laps, driver, season, gp = data.laps, state["driver"], int(state["season"]), state["gp"]
    kpi_row(_race_kpis(data) if driver == "All" else _driver_kpis(data, driver))

    section_card_open("Pace Heat Map", "Lap time Δ field median · teal = faster · red = slower")
    _chart(f"heatmap_v2_{season}_{gp}", lambda: _pace_heatmap(laps), scrollZoom=False, doubleClick=False, showTips=False)
    section_card_close()

    by_year = _laps_by_year(laps, season, gp)
    key = "_".join(map(str, (season, gp, *sorted(by_year))))
    left, right = st.columns([1, 1])
    with left:
        _fastest_laps_card(laps, by_year, key)
    with right:
        _stints_card(laps, by_year, key)
