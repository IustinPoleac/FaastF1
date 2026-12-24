"""Tab 00 — Race Overview."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ..components import cached_figure, kpi_row, section_card_close, section_card_open, safe_warn
from ..session import SessionData
from ..theme import COLORS, COMPOUND_COLOR, apply_theme, hex_to_rgba, compound_pattern, empty_fig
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
    is_pit  = z_delta.isna()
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

    max_lap = max(laps_order) if laps_order else 0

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


def _fastest_laps_table(laps: pd.DataFrame) -> pd.DataFrame:
    if "LapTimeSeconds" not in laps.columns:
        return pd.DataFrame()
    cols = ["Driver", "LapNumber", "LapTimeSeconds", "Compound"]
    available = [c for c in cols if c in laps.columns]
    fastest = (
        laps.dropna(subset=["LapTimeSeconds"])
        .sort_values("LapTimeSeconds")
        .drop_duplicates("Driver")
        [available]
        .sort_values("LapTimeSeconds")
        .head(20)
        .reset_index(drop=True)
    )
    if "LapNumber" in fastest.columns:
        fastest["LapNumber"] = fastest["LapNumber"].astype("Int64")
    fastest.index += 1
    return fastest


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

def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    laps     = data.laps
    driver   = state["driver"]

    # ── shared race-wide measurements ────────────────────────────────────
    total_pits = _total_pits(data.all_laps)

    n_drivers  = len(data.drivers)
    _lt        = laps["LapTimeSeconds"] if "LapTimeSeconds" in laps.columns else None
    field_best = float(_lt.min())    if _lt is not None and _lt.notna().any() else None
    best_drv   = laps.loc[_lt.idxmin(), "Driver"] if field_best is not None else "–"
    # Use only representative racing laps for the median: exclude pit in-laps,
    # out-laps, SC pileups, and formation laps by capping at 112% of the fastest lap.
    # This prevents slow laps from inflating the median by 10-15s.
    _lt_rep    = _lt[_lt <= field_best * 1.12] if field_best is not None and _lt is not None else _lt
    field_med  = float(_lt_rep.median()) if _lt_rep is not None and _lt_rep.notna().any() else None

    avg_pit_lap = _avg_pit_lap(data.all_laps)

    sc_str  = f"SC: {len(data.sc_laps)}L" if data.sc_laps else "No SC"
    vsc_str = f" · VSC: {len(data.vsc_laps)}L" if data.vsc_laps else ""

    # ── KPIs: driver-specific when a driver is selected ──────────────────
    if driver != "All":
        drv_laps = laps[laps["Driver"] == driver]
        _drv_lt  = drv_laps["LapTimeSeconds"] if "LapTimeSeconds" in drv_laps.columns else None
        drv_best = float(_drv_lt.min()) if _drv_lt is not None and _drv_lt.notna().any() else None
        drv_delta = (
            f"{(drv_best - field_best):+.3f}s"
            if drv_best is not None and field_best is not None else ""
        )
        drv_pits = _driver_pits(data.all_laps, driver)
        drv_position = "–"
        official = data.results[data.results["Driver"] == driver] if not data.results.empty else data.results
        if not official.empty and pd.notna(official["Position"].iloc[0]):
            drv_position = f"P{int(official['Position'].iloc[0])}"
        elif "Position" in drv_laps.columns and not drv_laps.empty:
            last_pos = drv_laps.sort_values("LapNumber")["Position"].dropna()
            if not last_pos.empty:
                drv_position = f"P{int(last_pos.iloc[-1])}"
        drv_tyre_age = "–"
        tyre_col = "TyreLife" if "TyreLife" in drv_laps.columns else "TyreAge" if "TyreAge" in drv_laps.columns else None
        if tyre_col:
            last_age = drv_laps.sort_values("LapNumber")[tyre_col].dropna()
            if not last_age.empty:
                drv_tyre_age = f"{int(last_age.iloc[-1])} laps"
        kpi_row([
            dict(label="Fastest Lap", value=fmt_lap(drv_best) if drv_best else "–",
                 delta=drv_delta, invert_delta=True,
                 foot_left=driver, foot_right=f"field: {fmt_lap(field_best)}" if field_best else ""),
            dict(label="Pit Stops", value=str(drv_pits),
                 foot_left=f"field total: {total_pits}",
                 foot_right=f"avg L{avg_pit_lap:.0f}" if avg_pit_lap else ""),
            dict(label="Finish Position", value=drv_position,
                 foot_left=f"{n_drivers} starters", foot_right="final"),
            dict(label="Last Tyre Age", value=drv_tyre_age,
                 foot_left=sc_str + vsc_str,
                 tone="accent" if data.sc_active or data.vsc_active else "default"),
        ])

    else:
        # ── race-wide KPIs ────────────────────────────────────────────────
        best_delta = (
            f"{(field_best - field_med):+.3f}s"
            if field_best is not None and field_med is not None else ""
        )
        kpi_row([
            dict(label="Fastest Lap", value=fmt_lap(field_best) if field_best else "–",
                 delta=best_delta, invert_delta=True,
                 foot_left=best_drv, foot_right="vs race pace median"),
            dict(label="Starters", value=str(n_drivers),
                 foot_left="field size",
                 foot_right="race grid"),
            dict(label="Race Distance", value=str(data.total_laps), unit="laps",
                 foot_left="full distance"),
            dict(label="Safety Car", value=sc_str + vsc_str,
                 foot_left="flag periods",
                 tone="accent" if data.sc_active or data.vsc_active else "default"),
        ])

    # ── pace heatmap ──────────────────────────────────────────────────────
    section_card_open(
        "Pace Heat Map",
        "Lap time Δ field median · teal = faster · red = slower",
    )
    try:
        _hkey = f"heatmap_v2_{state['season']}_{state['gp']}"
        fig_heat = cached_figure(_hkey, lambda: _pace_heatmap(laps))
        st.plotly_chart(fig_heat, use_container_width=True, config={
            "displayModeBar": False,
            "scrollZoom": False,
            "doubleClick": False,
            "showTips": False,
        })
    except (KeyError, ValueError) as e:
        safe_warn("Chart error", e)
    section_card_close()

    # ── bottom row: YoY comparison + charts ─────────────────────────────
    season_now = int(state["season"])
    gp_name = state["gp"]
    past_opts = [y for y in range(2018, season_now)][::-1]
    cmp_years_all: list[int] = []
    with st.expander("Compare these charts with past seasons (same Grand Prix)", expanded=False):
        st.caption("Pick up to 4 years. Extra selections are ignored to keep charts readable.")
        yr_cols = st.columns(6)
        for idx, year in enumerate(past_opts):
            with yr_cols[idx % 6]:
                if st.checkbox(
                    str(year),
                    key=f"overview_yoy_chk_{season_now}_{gp_name}_{year}",
                ):
                    cmp_years_all.append(year)
    cmp_years = cmp_years_all[:4]
    if len(cmp_years_all) > 4:
        st.caption("Showing the first 4 selected years only.")

    laps_by_year: dict[int, pd.DataFrame] = {season_now: laps}
    failed_years: list[int] = []
    for y in cmp_years:
        ext = _cached_race_laps(y, gp_name)
        if ext is None or ext.empty:
            failed_years.append(y)
        else:
            laps_by_year[y] = ext
    if failed_years:
        st.caption(
            "Could not load comparison session(s): "
            + ", ".join(str(x) for x in sorted(failed_years))
        )

    multi = len(laps_by_year) > 1
    y_key = "_".join(str(x) for x in sorted(laps_by_year.keys()))

    col_a, col_b = st.columns([1, 1])
    with col_a:
        lad_sub = (
            "One best lap per driver · Δ to each season’s session best · columns = season"
            if multi else
            "One best lap per driver · bars show Δ to session best"
        )
        section_card_open("Fastest Lap Delta Ladder", lad_sub)
        try:
            if multi:
                fig_ladder = cached_figure(
                    f"ladder_yoy_{season_now}_{gp_name}_{y_key}",
                    lambda: _fastest_delta_compare_figure(dict(laps_by_year)),
                )
            else:
                fig_ladder = cached_figure(
                    f"ladder_{season_now}_{gp_name}",
                    lambda: _fastest_delta_ladder(laps),
                )
            st.plotly_chart(
                fig_ladder,
                use_container_width=True,
                config={"displayModeBar": False},
            )
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()

    with col_b:
        stint_sub = (
            "Dot/lollipop by season · laps per stint · field aggregate"
            if multi else
            "Laps per stint · across all drivers"
        )
        section_card_open("Avg Stint Length by Compound", stint_sub)
        try:
            if multi:
                fig_stints = cached_figure(
                    f"stint_yoy_{season_now}_{gp_name}_{y_key}",
                    lambda: _stint_bar_compare(dict(laps_by_year)),
                )
                st.plotly_chart(
                    fig_stints,
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            elif "Stint" in laps.columns and "Compound" in laps.columns:
                fig_stints = cached_figure(
                    f"stint_{season_now}_{gp_name}",
                    lambda: _stint_bar_single(_stint_agg_by_compound(laps)),
                )
                st.plotly_chart(
                    fig_stints,
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            else:
                st.info("Stint data not available for this session.")
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()
