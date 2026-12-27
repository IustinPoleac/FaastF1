"""Tab 02 — Pit Probability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import PIT_BOX_THRESHOLD, PIT_DECISION_THRESHOLD
from src.data.pit_times import cost_per_lap, typical
from ..charts import build_pit_probability_bars, build_pit_window_heatmap, build_probability_river
from ..components import (
    cached_figure, cached_value, empty_state, kpi_row, race_banner,
    section_card_close, section_card_open, safe_warn,)
from ..session import SessionData
from ..theme import COLORS


def _actual_pit_laps(data: SessionData, driver: str) -> list[int]:
    laps = data.all_laps
    stops = laps[(laps["Driver"] == driver) & (laps["PitStop"] == 1)]
    return sorted(stops["LapNumber"].astype(int).tolist())


def _empty_kpi_row(model_key: str, alpha: float) -> None:
    kpi_row([
        dict(label="Pit Prob Now", value="–", unit="next 3L", foot_left=f"Threshold {alpha:.0%}"),
        dict(label="Pit ETA", value="–", unit="laps", foot_left="window: –"),
        dict(label="Peak Window", value="–", unit="", foot_left=model_key),
        dict(label="Decision", value="–", unit="", foot_left="Select one driver"),
    ])


def _pit_exit_projection(laps: pd.DataFrame, driver: str, sim_lap: int, pit_time: float) -> dict | None:
    """Where the driver would rejoin after stopping at the end of `sim_lap`.

    Compares session clocks at the finish line of that lap, so only cars still
    running on the lap are counted and nobody's dropped laps distort the order.
    """
    cur = laps[laps["LapNumber"] == sim_lap].dropna(subset=["TimeSeconds"])
    if driver not in cur["Driver"].values:
        return None
    me = cur[cur["Driver"] == driver].iloc[0]
    pit_loss = float(cost_per_lap(cur[cur["Driver"] == driver], pit_time)[0])

    exit_time = float(me["TimeSeconds"]) + pit_loss
    rivals = cur[cur["Driver"] != driver].sort_values("TimeSeconds")
    ahead = rivals[rivals["TimeSeconds"] <= exit_time]
    behind = rivals[rivals["TimeSeconds"] > exit_time]
    ahead_gap = exit_time - float(ahead["TimeSeconds"].iloc[-1]) if len(ahead) else np.nan
    return {
        "pit_loss": pit_loss,
        "before_pos": int(me["Position"]) if pd.notna(me["Position"]) else None,
        "projected_pos": len(ahead) + 1,
        "field_size": len(cur),
        "ahead_driver": ahead["Driver"].iloc[-1] if len(ahead) else None,
        "ahead_gap": ahead_gap,
        "behind_driver": behind["Driver"].iloc[0] if len(behind) else None,
        "behind_gap": float(behind["TimeSeconds"].iloc[0]) - exit_time if len(behind) else np.nan,
        "clean_air_delta": ahead_gap if len(ahead) else 0.0,
    }


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    from ..help import tab_intro, glossary_expander
    tab_intro(
        "When should this driver pit?",
        "The model scores every lap from 0–100%: how likely is a pit stop in the next 3 laps. "
        f"On an average lap that is about 8%, so from {PIT_DECISION_THRESHOLD:.0%} a stop is called likely, and from {PIT_BOX_THRESHOLD:.0%} the call is box.",
        "The heatmap below shows all drivers at once — darker red = higher pit urgency. "
        "Select one driver in the sidebar for a lap-by-lap breakdown.",
    )
    glossary_expander(["Pit probability", "Pit stop", "Tyre age", "Safety Car (SC)",
                       "Virtual Safety Car (VSC)", "Deg cliff", "Confidence"])

    model_key = state["model"]
    alpha     = state["confidence"]
    driver    = state["driver"]
    action_threshold = PIT_DECISION_THRESHOLD

    # Cliff alert: flash an orange banner when the Kalman filter detected a
    # step-change in tyre degradation on the latest lap.
    if driver != "All" and not feat_view.empty and "KF_DegCliff" in feat_view.columns:
        if int(feat_view["KF_DegCliff"].iloc[-1]) == 1:
            race_banner(
                "DEG",
                "Kalman filter detected a step change in tyre degradation",
                right="Tyre cliff — consider pit",
            )

    # This tab requires a single driver: per-lap probability needs a coherent
    # lap sequence. "All" concatenates 20 drivers, producing a meaningless gauge.
    if driver == "All":
        _empty_kpi_row(model_key, action_threshold)
        section_card_open(
            "Pit Window Overlap",
            "P(pit ≤ 3L) across the full field · red = high probability",
        )
        try:
            season = state.get("season")
            gp = state.get("gp")
            fig_heat = cached_value(
                f"pit_window_heat_{season}_{gp}_{alpha}_{state.get('lap')}",
                lambda: build_pit_window_heatmap(feat_view, alpha),
            )
            st.plotly_chart(fig_heat, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "Select a specific driver in the sidebar to see the per-lap gauge and decision card."
            )
        except (KeyError, ValueError) as e:
            safe_warn("Heatmap error", e)
            empty_state(
                icon="◎",
                heading="Select a driver",
                hint="Lap-by-lap pit probability and decision gauge require a single car's data.",
                action="← Use the driver selector in the sidebar",
            )
        section_card_close()

        section_card_open(
            "Pit Probability River",
            "P(pit ≤ 3L) per driver over the race · dotted lines = actual pit stops",
        )
        try:
            fig_river = cached_value(
                f"pit_river_{season}_{gp}_{state.get('lap')}",
                lambda: build_probability_river(feat_view, action_threshold),
            )
            st.plotly_chart(fig_river, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "Overlapping rivers show model agreement across the field. "
                "When rivers diverge, drivers are in different strategic windows."
            )
        except (KeyError, ValueError) as e:
            safe_warn("River chart error", e)
        section_card_close()
        return

    try:
        actual_pit_laps = _actual_pit_laps(data, driver)
        season = state.get("season")
        gp = state.get("gp")
        confidence = state.get("confidence")
        pit_key = (
            f"pitprob_v2_{season}_{gp}_{driver}_{model_key}"
            f"_{action_threshold}_{confidence}_{state.get('lap')}"
        )
        fig, meta = cached_value(
            pit_key,
            lambda: build_pit_probability_bars(
                feat_view, model_key, action_threshold,
                actual_pit_laps=actual_pit_laps, coverage=alpha,
            ),
        )
        prob_df   = meta.get("prob_df", pd.DataFrame())
        r         = meta.get("r", {})
        probs     = meta.get("probs", np.array([]))
        sim_key = f"pit_sim_lap_{driver}"
        lap_series = prob_df["LapNumber"].astype(int) if not prob_df.empty else pd.Series(dtype=int)
        last_available_lap = int(lap_series.iloc[-1]) if not prob_df.empty else 0
        selected_lap = int(st.session_state.get(sim_key, last_available_lap))
        if not prob_df.empty:
            selected_lap = int(np.clip(selected_lap, int(lap_series.min()), int(lap_series.max())))
            sel_rows = prob_df[prob_df["LapNumber"].astype(int) == selected_lap]
            sel_row = sel_rows.iloc[-1] if not sel_rows.empty else prob_df.iloc[-1]
            current_lap = int(sel_row["LapNumber"])
            last_p = float(sel_row["P"])
            prev_candidates = prob_df[prob_df["LapNumber"].astype(int) < current_lap]
            prev_p = float(prev_candidates.iloc[-1]["P"]) if not prev_candidates.empty else last_p
        else:
            current_lap = 0
            last_p = 0.0
            prev_p = 0.0
        peak_p = float(probs.max()) if len(probs) > 0 else 0.0

        # Guard against lap 0 (formation lap artifact) and empty data.
        _peak_lap_raw = (
            int(prob_df.loc[prob_df["P"].idxmax(), "LapNumber"])
            if not prob_df.empty else 0
        )
        peak_lap_unit = f"L{_peak_lap_raw}" if _peak_lap_raw > 0 else "–"

        avg_conf  = float(prob_df["Conf"].mean()) if not prob_df.empty else 0.0
        threshold = r.get("threshold", alpha)

        prob_delta_str = f"{(last_p - prev_p):+.0%}" if len(probs) > 1 else ""
        gauge_color = COLORS["accent"] if last_p > action_threshold else COLORS["text_3"]
        current_lap_txt = f"L{current_lap}" if current_lap > 0 else "–"

        above_df = (
            prob_df[(prob_df["P"] >= action_threshold) & (prob_df["LapNumber"].astype(int) >= current_lap)]
            if not prob_df.empty else pd.DataFrame()
        )
        if not above_df.empty:
            next_lap = int(above_df["LapNumber"].iloc[0])
            eta_laps = max(0, next_lap - current_lap)
            pit_eta_value = "NOW" if eta_laps == 0 else str(eta_laps)
            window_text = f"L{int(above_df['LapNumber'].min())}–L{int(above_df['LapNumber'].max())}"
        else:
            pit_eta_value = "–"
            window_text = "No clear window"

        if last_p >= PIT_BOX_THRESHOLD:
            decision_value = "BOX"
            decision_tone = "accent"
            decision_rule = f"{last_p:.0%} is above the {PIT_BOX_THRESHOLD:.0%} box line"
        elif last_p >= action_threshold:
            decision_value = "STOP LIKELY"
            decision_tone = "default"
            decision_rule = f"{last_p:.0%}, box line at {PIT_BOX_THRESHOLD:.0%}"
        else:
            decision_value = "STAY OUT"
            decision_tone = "default"
            decision_rule = f"P(now) {last_p:.0%} < {action_threshold:.0%}"

        kpi_row([
            dict(label="Pit Prob Now", value=f"{last_p:.0%}", unit="next 3L",
                 tone="accent" if last_p > action_threshold else "default",
                 foot_left=f"Threshold {action_threshold:.0%}", foot_right=f"Now {current_lap_txt}", delta=prob_delta_str),
            dict(label="Pit ETA", value=pit_eta_value, unit="laps", foot_left=f"window: {window_text}"),
            dict(label="Peak Window", value=f"{peak_p:.0%}", unit=peak_lap_unit, foot_left=model_key),
            dict(label="Decision", value=decision_value, unit="", tone=decision_tone, foot_left=decision_rule),
        ])

        laps = data.all_laps
        drv_laps = laps[laps["Driver"] == driver].copy() if "Driver" in laps.columns else pd.DataFrame()
        max_lap = int(drv_laps["LapNumber"].max()) if not drv_laps.empty and "LapNumber" in drv_laps.columns else 0
        min_lap = int(drv_laps["LapNumber"].min()) if not drv_laps.empty and "LapNumber" in drv_laps.columns else 1
        if max_lap > 0:
            section_card_open(
                "Pit Exit Simulator",
                "If this driver pits on lap X, estimate where they rejoin.",
            )
            sim_lap = st.slider(
                "Sim lap",
                min_value=min_lap,
                max_value=max_lap,
                value=int(np.clip(selected_lap if selected_lap > 0 else max_lap, min_lap, max_lap)),
                key=sim_key,
            )
            sim = _pit_exit_projection(laps, driver, sim_lap, typical(state["season"], state["gp"]))
            if sim is None:
                st.info("Not enough lap timing data to estimate pit exit position for this lap.")
            else:
                kpi_row([
                    dict(
                        label="Projected Rejoin",
                        value=f"P{sim['projected_pos']}",
                        unit=f"/ {sim['field_size']}",
                        foot_left=f"if pit at L{sim_lap}",
                    ),
                    dict(
                        label="Current vs Projected",
                        value=(f"P{sim['before_pos']} → P{sim['projected_pos']}" if sim["before_pos"] else f"P{sim['projected_pos']}"),
                        unit="position",
                        foot_left=f"pit loss {sim['pit_loss']:.1f}s",
                    ),
                    dict(
                        label="Car Ahead",
                        value=sim["ahead_driver"] or "Clean air",
                        unit="after pit",
                        foot_left=(
                            f"gap {sim['ahead_gap']:.1f}s"
                            if np.isfinite(sim["ahead_gap"]) else "no car ahead"
                        ),
                    ),
                    dict(
                        label="Car Behind",
                        value=sim["behind_driver"] or "Tail",
                        unit="after pit",
                        foot_left=(
                            f"gap {sim['behind_gap']:.1f}s"
                            if np.isfinite(sim["behind_gap"]) else "no car behind"
                        ),
                    ),
                ])
                st.caption(
                    f"Delta to clean air: {sim['clean_air_delta']:.1f}s "
                    f"({'traffic risk' if sim['clean_air_delta'] < 2.0 else 'manageable gap'})."
                )
            section_card_close()

        col_gauge, col_chart = st.columns([1, 3])
        with col_gauge:
            section_card_open("Current Lap Risk", f"{driver} · L{current_lap} · next 3 laps")
            decision_color = COLORS["accent"] if decision_value == "BOX" else COLORS["text"]
            risk_zone = "HIGH" if last_p >= PIT_BOX_THRESHOLD else ("LIKELY" if last_p >= action_threshold else "LOW")
            trend_df = prob_df.tail(10).copy() if not prob_df.empty else pd.DataFrame()
            trend_fig = go.Figure()
            if not trend_df.empty:
                trend_fig.add_trace(go.Scatter(
                    x=trend_df["LapNumber"],
                    y=trend_df["P"],
                    mode="lines",
                    line=dict(color=COLORS["accent"], width=2),
                    fill="tozeroy",
                    fillcolor="rgba(232,0,45,0.10)",
                    hovertemplate="L%{x}<br>P: %{y:.0%}<extra></extra>",
                    showlegend=False,
                ))
                for level in (action_threshold, PIT_BOX_THRESHOLD):
                    trend_fig.add_hline(y=level, line_dash="dash", line_color=COLORS["line"], line_width=1)
                trend_fig.update_layout(
                    height=110,
                    margin=dict(l=0, r=0, t=0, b=0),
                    xaxis=dict(visible=False),
                    yaxis=dict(visible=False, range=[0, max(action_threshold + 0.08, float(trend_df["P"].max()) * 1.35, 0.15)]),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
            st.markdown(
                (
                    f'<div style="padding:2px 0 8px;">'
                    f'<div style="font-family:JetBrains Mono,monospace;font-size:28px;font-weight:800;">{last_p:.0%} '
                    f'<span style="font-size:14px;color:{decision_color};margin-left:8px;">{decision_value}</span></div>'
                    f'<div style="margin-top:6px;height:10px;border-radius:999px;background:rgba(255,255,255,0.10);position:relative;">'
                    f'<div style="height:10px;border-radius:999px;background:{COLORS["accent"] if last_p >= action_threshold else COLORS["text_3"]};width:{max(2, int(last_p * 100))}%;"></div>'
                    f'<div style="position:absolute;left:{int(action_threshold*100)}%;top:-3px;width:2px;height:16px;background:rgba(255,255,255,0.55);"></div>'
                    f'</div>'
                    f'<div style="display:flex;justify-content:space-between;margin-top:6px;font-size:11px;color:rgba(255,255,255,0.72);">'
                    f'<span>Zone: {risk_zone}</span><span>Threshold {action_threshold:.0%}</span></div>'
                    f'<div style="margin-top:8px;font-size:12px;color:rgba(255,255,255,0.82);">Peak in window: '
                    f'<b>{peak_p:.0%}</b> at <b>{peak_lap_unit}</b></div>'
                    f'</div>'
                ),
                unsafe_allow_html=True,
            )
            if not trend_df.empty:
                st.plotly_chart(trend_fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                f"Rule @ {current_lap_txt}: {decision_rule} · τ={threshold:.3f} · margin={avg_conf:.2f}"
            )
            section_card_close()
        with col_chart:
            pit_laps_txt = ", ".join(f"L{lap}" for lap in actual_pit_laps) if actual_pit_laps else "none in data"
            section_card_open(
                "Per-Lap Pit Probability",
                (
                    f"P(pit ≤ 3L) · {driver} · {model_key} · "
                    f"◆ = actual {driver} pit laps ({pit_laps_txt}) · "
                    f"▲ = predicted window · — = {action_threshold:.0%} action threshold"
                ),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            section_card_close()

    except (KeyError, ValueError) as e:
        _empty_kpi_row(model_key, action_threshold)
        safe_warn("This view could not be drawn", e)
