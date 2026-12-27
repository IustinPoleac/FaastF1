"""Tab 02 — Pit Probability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import PIT_BOX_THRESHOLD, PIT_DECISION_THRESHOLD
from src.data.pit_times import cost_per_lap, typical

from ..charts import build_pit_probability_bars, build_pit_window_heatmap, build_probability_river
from ..components import (
    cached_value,
    empty_state,
    kpi_row,
    race_banner,
    safe_warn,
    section_card_close,
    section_card_open,
)
from ..help import glossary_expander, tab_intro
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


@dataclass
class _Moment:
    """The prediction on one lap, next to the lap before it and the rest of the race."""

    lap: int
    chance: float
    before: float
    peak: float
    peak_lap: str
    next_call: int | None     # first lap from here on with a call
    window: str
    margin: float             # average distance between the two likeliest outcomes
    laps: pd.DataFrame

    @property
    def call(self) -> str:
        return "BOX" if self.chance >= PIT_BOX_THRESHOLD else "STOP LIKELY" if self.chance >= PIT_DECISION_THRESHOLD else "STAY OUT"

    @property
    def rule(self) -> str:
        if self.call == "BOX":
            return f"{self.chance:.0%} is above the {PIT_BOX_THRESHOLD:.0%} box line"
        if self.call == "STOP LIKELY":
            return f"{self.chance:.0%}, box line at {PIT_BOX_THRESHOLD:.0%}"
        return f"P(now) {self.chance:.0%} < {PIT_DECISION_THRESHOLD:.0%}"


def _moment(laps: pd.DataFrame, wanted: int | None) -> _Moment:
    """The lap picked in the simulator, or the last one."""
    if laps.empty:
        return _Moment(0, 0.0, 0.0, 0.0, "–", None, "No clear window", 0.0, laps)
    number = laps["LapNumber"].astype(int)
    lap = int(np.clip(wanted or number.iloc[-1], number.min(), number.max()))
    here = laps[number == lap]
    row = here.iloc[-1] if len(here) else laps.iloc[-1]
    lap, chance = int(row["LapNumber"]), float(row["P"])
    earlier = laps[number < lap]
    calls = number[(laps["P"] >= PIT_DECISION_THRESHOLD) & (number >= lap)]
    return _Moment(
        lap=lap, chance=chance, before=float(earlier["P"].iloc[-1]) if len(earlier) else chance,
        peak=float(laps["P"].max()), peak_lap=f"L{int(laps.loc[laps['P'].idxmax(), 'LapNumber'])}",
        next_call=int(calls.iloc[0]) if len(calls) else None,
        window=f"L{calls.min()}–L{calls.max()}" if len(calls) else "No clear window",
        margin=float(laps["Conf"].mean()), laps=laps,
    )


def _cliff_banner(driver: str, feat_view: pd.DataFrame) -> None:
    """Orange banner when the Kalman filter found a sudden loss of grip on the latest lap."""
    if driver == "All" or feat_view.empty or "KF_DegCliff" not in feat_view.columns:
        return
    if int(feat_view["KF_DegCliff"].iloc[-1]) == 1:
        race_banner("DEG", "Kalman filter detected a step change in tyre degradation", right="Tyre cliff — consider pit")


def _field_view(state: dict, feat_view: pd.DataFrame) -> None:
    """All drivers at once. A gauge would be meaningless here: it needs the laps of one car in order."""
    key, alpha = f"{state.get('season')}_{state.get('gp')}", state["confidence"]
    _empty_kpi_row(state["model"], PIT_DECISION_THRESHOLD)
    section_card_open("Pit Window Overlap", "P(pit ≤ 3L) across the full field · red = high probability")
    try:
        heat = cached_value(f"pit_window_heat_{key}_{alpha}_{state.get('lap')}", lambda: build_pit_window_heatmap(feat_view, alpha))
        st.plotly_chart(heat, width="stretch", config={"displayModeBar": False})
        st.caption("Select a specific driver in the sidebar to see the per-lap gauge and decision card.")
    except (KeyError, ValueError) as e:
        safe_warn("Heatmap error", e)
        empty_state(
            icon="◎",
            heading="Select a driver",
            hint="Lap-by-lap pit probability and decision gauge require a single car's data.",
            action="← Use the driver selector in the sidebar",
        )
    section_card_close()

    section_card_open("Pit Probability River", "P(pit ≤ 3L) per driver over the race · dotted lines = actual pit stops")
    try:
        river = cached_value(f"pit_river_{key}_{state.get('lap')}", lambda: build_probability_river(feat_view, PIT_DECISION_THRESHOLD))
        st.plotly_chart(river, width="stretch", config={"displayModeBar": False})
        st.caption(
            "Overlapping rivers show model agreement across the field. "
            "When rivers diverge, drivers are in different strategic windows."
        )
    except (KeyError, ValueError) as e:
        safe_warn("River chart error", e)
    section_card_close()


def _decision_kpis(now: _Moment, model_key: str) -> list[dict]:
    likely, box = now.chance > PIT_DECISION_THRESHOLD, now.call == "BOX"
    wait = None if now.next_call is None else now.next_call - now.lap
    return [
        dict(label="Pit Prob Now", value=f"{now.chance:.0%}", unit="next 3L", tone="accent" if likely else "default",
             foot_left=f"Threshold {PIT_DECISION_THRESHOLD:.0%}", foot_right=f"Now L{now.lap}" if now.lap else "Now –",
             delta=f"{now.chance - now.before:+.0%}" if len(now.laps) > 1 else ""),
        dict(label="Pit ETA", value="–" if wait is None else str(wait) if wait else "NOW", unit="laps", foot_left=f"window: {now.window}"),
        dict(label="Peak Window", value=f"{now.peak:.0%}", unit=now.peak_lap, foot_left=model_key),
        dict(label="Decision", value=now.call, unit="", tone="accent" if box else "default", foot_left=now.rule),
    ]


def _rejoin_kpis(sim: dict, lap: int) -> list[dict]:
    place = f"P{sim['projected_pos']}"

    def gap(name: str, nobody: str) -> str:
        return f"gap {sim[name]:.1f}s" if np.isfinite(sim[name]) else nobody

    return [
        dict(label="Projected Rejoin", value=place, unit=f"/ {sim['field_size']}", foot_left=f"if pit at L{lap}"),
        dict(label="Current vs Projected", value=f"P{sim['before_pos']} → {place}" if sim["before_pos"] else place,
             unit="position", foot_left=f"pit loss {sim['pit_loss']:.1f}s"),
        dict(label="Car Ahead", value=sim["ahead_driver"] or "Clean air", unit="after pit", foot_left=gap("ahead_gap", "no car ahead")),
        dict(label="Car Behind", value=sim["behind_driver"] or "Tail", unit="after pit", foot_left=gap("behind_gap", "no car behind")),
    ]


def _exit_simulator(state: dict, laps: pd.DataFrame, start_lap: int, key: str) -> None:
    """Where the car comes out after a stop on a lap of your choice."""
    driver = state["driver"]
    own = laps.loc[laps["Driver"] == driver, "LapNumber"]
    if own.empty:
        return
    first, last = int(own.min()), int(own.max())
    section_card_open("Pit Exit Simulator", "If this driver pits on lap X, estimate where they rejoin.")
    lap = st.slider("Sim lap", min_value=first, max_value=last, value=int(np.clip(start_lap or last, first, last)), key=key)
    sim = _pit_exit_projection(laps, driver, lap, typical(state["season"], state["gp"]))
    if sim is None:
        st.info("Not enough lap timing data to estimate pit exit position for this lap.")
    else:
        kpi_row(_rejoin_kpis(sim, lap))
        risk = "traffic risk" if sim["clean_air_delta"] < 2.0 else "manageable gap"
        st.caption(f"Delta to clean air: {sim['clean_air_delta']:.1f}s ({risk}).")
    section_card_close()


def _trend(laps: pd.DataFrame) -> go.Figure:
    """The last ten laps as a small line with both call levels."""
    fig = go.Figure(go.Scatter(
        x=laps["LapNumber"], y=laps["P"], mode="lines", line=dict(color=COLORS["accent"], width=2),
        fill="tozeroy", fillcolor="rgba(232,0,45,0.10)", hovertemplate="L%{x}<br>P: %{y:.0%}<extra></extra>", showlegend=False,
    ))
    for level in (PIT_DECISION_THRESHOLD, PIT_BOX_THRESHOLD):
        fig.add_hline(y=level, line_dash="dash", line_color=COLORS["line"], line_width=1)
    top = max(PIT_DECISION_THRESHOLD + 0.08, float(laps["P"].max()) * 1.35, 0.15)
    return fig.update_layout(
        height=110, margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(visible=False), yaxis=dict(visible=False, range=[0, top]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )


def _risk_card(now: _Moment, driver: str, threshold: float) -> None:
    section_card_open("Current Lap Risk", f"{driver} · L{now.lap} · next 3 laps")
    call_color = COLORS["accent"] if now.call == "BOX" else COLORS["text"]
    zone = {"BOX": "HIGH", "STOP LIKELY": "LIKELY", "STAY OUT": "LOW"}[now.call]
    bar = COLORS["accent"] if now.chance >= PIT_DECISION_THRESHOLD else COLORS["text_3"]
    level = PIT_DECISION_THRESHOLD
    small = "margin-top:6px;font-size:11px;color:rgba(255,255,255,0.72);"
    st.markdown(
        '<div style="padding:2px 0 8px;">'
        f'<div style="font-family:JetBrains Mono,monospace;font-size:28px;font-weight:800;">{now.chance:.0%} '
        f'<span style="font-size:14px;color:{call_color};margin-left:8px;">{now.call}</span></div>'
        '<div style="margin-top:6px;height:10px;border-radius:999px;background:rgba(255,255,255,0.10);position:relative;">'
        f'<div style="height:10px;border-radius:999px;background:{bar};width:{max(2, int(now.chance * 100))}%;"></div>'
        f'<div style="position:absolute;left:{int(level * 100)}%;top:-3px;width:2px;height:16px;background:rgba(255,255,255,0.55);"></div>'
        '</div>'
        f'<div style="display:flex;justify-content:space-between;{small}">'
        f'<span>Zone: {zone}</span><span>Threshold {level:.0%}</span></div>'
        '<div style="margin-top:8px;font-size:12px;color:rgba(255,255,255,0.82);">Peak in window: '
        f'<b>{now.peak:.0%}</b> at <b>{now.peak_lap}</b></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    if not now.laps.empty:
        st.plotly_chart(_trend(now.laps.tail(10)), width="stretch", config={"displayModeBar": False})
    lap = f"L{now.lap}" if now.lap else "–"
    st.caption(f"Rule @ {lap}: {now.rule} · τ={threshold:.3f} · margin={now.margin:.2f}")
    section_card_close()


def _driver_view(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    driver, model_key, coverage = state["driver"], state["model"], state["confidence"]
    stops = _actual_pit_laps(data, driver)
    fig, meta = cached_value(
        f"pitprob_v2_{state.get('season')}_{state.get('gp')}_{driver}_{model_key}_{coverage}_{state.get('lap')}",
        lambda: build_pit_probability_bars(feat_view, model_key, PIT_DECISION_THRESHOLD, actual_pit_laps=stops, coverage=coverage),
    )
    slider = f"pit_sim_lap_{driver}"
    now = _moment(meta.get("prob_df", pd.DataFrame()), st.session_state.get(slider))
    kpi_row(_decision_kpis(now, model_key))
    _exit_simulator(state, data.all_laps, now.lap, slider)

    gauge, chart = st.columns([1, 3])
    with gauge:
        _risk_card(now, driver, meta.get("r", {}).get("threshold", coverage))
    with chart:
        real = ", ".join(f"L{lap}" for lap in stops) if stops else "none in data"
        section_card_open(
            "Per-Lap Pit Probability",
            f"P(pit ≤ 3L) · {driver} · {model_key} · ◆ = actual {driver} pit laps ({real}) · "
            f"▲ = predicted window · — = {PIT_DECISION_THRESHOLD:.0%} action threshold",
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        section_card_close()


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    tab_intro(
        "When should this driver pit?",
        "The model scores every lap from 0–100%: how likely is a pit stop in the next 3 laps. "
        f"On an average lap that is about 8%, so from {PIT_DECISION_THRESHOLD:.0%} a stop is called likely, "
        f"and from {PIT_BOX_THRESHOLD:.0%} the call is box.",
        "The heatmap below shows all drivers at once — darker red = higher pit urgency. "
        "Select one driver in the sidebar for a lap-by-lap breakdown.",
    )
    glossary_expander(["Pit probability", "Pit stop", "Tyre age", "Safety Car (SC)",
                       "Virtual Safety Car (VSC)", "Deg cliff", "Confidence"])
    _cliff_banner(state["driver"], feat_view)
    if state["driver"] == "All":
        _field_view(state, feat_view)
        return
    try:
        _driver_view(state, data, feat_view)
    except (KeyError, ValueError) as e:
        _empty_kpi_row(state["model"], PIT_DECISION_THRESHOLD)
        safe_warn("This view could not be drawn", e)
