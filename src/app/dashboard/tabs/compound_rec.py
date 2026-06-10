"""Tab 04 — Compound Recommendation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data.processor import prepare_X_y_multiclass
from ..charts import (
    build_best_option_timeline,
    build_compound_sankey,
    build_compound_stacked_bars,
    build_pit_vs_nopit_chart,
    build_stint_forecast,
)
from ..components import (
    cached_figure, cached_value, empty_state, kpi_row, race_banner,
    section_card_close, section_card_open, stat_row_html, safe_warn,)
from ..models import align_X_to_model, filter_viable_compounds, load_xgb_multi
from ..session import SessionData
from ..theme import COLORS, COMPOUND_NAMES, apply_theme


def _driver_signal_scores(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Heuristic per-feature push toward PIT (+) vs STAY (-) for latest lap."""
    if feat_df.empty:
        return pd.DataFrame(columns=["Factor", "Score"])
    row = feat_df.iloc[-1]

    tyre_age = float(row.get("TyreAge", 0.0))
    lap_delta = float(row.get("LapTimeDelta", 0.0))
    stint_pos = float(row.get("StintPosition", 0.0))
    undercut = float(row.get("UndercutOpportunity", 0.0))
    safety_car = float(row.get("SafetyCar", 0.0))
    vsc = float(row.get("VSC", 0.0))

    # Normalized heuristic contributions in [-1, 1]
    scores = {
        "Tyre age": np.clip((tyre_age - 12.0) / 10.0, -1.0, 1.0),
        "Pace drop": np.clip(lap_delta / 1.5, -1.0, 1.0),
        "Stint phase": np.clip((stint_pos - 0.45) / 0.35, -1.0, 1.0),
        "Undercut chance": 0.75 if undercut >= 1 else -0.20,
        "Track state (SC/VSC)": 0.55 if (safety_car >= 1 or vsc >= 1) else -0.10,
    }
    out = pd.DataFrame({"Factor": list(scores.keys()), "Score": list(scores.values())})
    out["Abs"] = out["Score"].abs()
    out = out.sort_values("Abs", ascending=True).drop(columns=["Abs"])
    return out


def _build_drivers_call_chart(signal_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if signal_df.empty:
        fig = apply_theme(fig, height=220)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig
    colors = [COLORS["accent"] if s >= 0 else COLORS["stay"] for s in signal_df["Score"]]
    fig.add_trace(go.Bar(
        x=signal_df["Score"],
        y=signal_df["Factor"],
        orientation="h",
        marker_color=colors,
        customdata=np.abs(signal_df["Score"].values),
        hovertemplate="%{y}<br>Influence: %{x:.2f}<extra></extra>",
        showlegend=False,
    ))
    fig.add_vline(x=0, line_color="rgba(255,255,255,0.25)")
    fig.update_layout(
        xaxis_title="Influence ( + PIT / - STAY )",
        yaxis_title="",
        xaxis_range=[-1.05, 1.05],
        margin=dict(l=8, r=8, t=8, b=8),
    )
    h = max(220, len(signal_df) * 40 + 48)
    fig = apply_theme(fig, height=h)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    from ..help import tab_intro, glossary_expander
    tab_intro(
        "Which tyre should the driver switch to?",
        "If the model says a pit stop is coming, this shows which tyre compound is "
        "the best choice — SOFT for speed, MEDIUM for balance, HARD for longevity.",
        "The prediction set shows all options the model considers statistically plausible "
        "at 90% confidence, not just the single top pick.",
    )
    glossary_expander(["Tyre compound", "Prediction set", "Conformal prediction",
                       "Undercut", "Overcut", "Two-compound rule", "Deg rate"])

    driver = state.get("driver")
    if driver != "All" and not feat_view.empty and "KF_DegCliff" in feat_view.columns:
        if int(feat_view["KF_DegCliff"].iloc[-1]) == 1:
            race_banner(
                "DEG",
                "Kalman filter detected a step change in tyre degradation",
                right="Tyre cliff — compound choice is urgent",
            )

    model = load_xgb_multi()
    coverage = state["confidence"]
    # Exploration threshold for chart highlights — intentionally lower than
    # PIT_DECISION_THRESHOLD (0.75) in pit_probability.py. This tab shows the
    # *window* of candidate laps; the actual "pit now" decision lives in PIT PROB.
    action_threshold = float(np.clip((1.0 - coverage) + 0.05, 0.12, 0.40))

    if model is None:
        st.warning("Multiclass model not trained. Run: `python src/models/pitstop.py`")
        return

    if driver == "All":
        section_card_open(
            "Strategy Flow",
            "Compound transitions across the field · node width = number of drivers",
        )
        try:
            season = state.get("season")
            gp = state.get("gp")
            fig_sankey = cached_figure(
                f"compound_sankey_{season}_{gp}",
                lambda: build_compound_sankey(data),
            )
            st.plotly_chart(fig_sankey, use_container_width=True, config={"displayModeBar": False})
            st.caption("S1·SOFT = Stint 1 on Soft. Links show driver counts transitioning between compounds.")
        except (KeyError, ValueError) as e:
            safe_warn("Sankey error", e)
        section_card_close()
        empty_state(
            icon="◎",
            heading="Select a driver for compound recommendations",
            hint="Latest-lap signals and compound probabilities are per-car.",
            action="← Use the driver selector in the sidebar",
        )
        return

    from ..inference import predict_pitstop

    season = state.get("season")
    gp = state.get("gp")

    def _build_rec():
        X_loc, _, feature_cols = prepare_X_y_multiclass(feat_view)
        X_loc, feature_cols = align_X_to_model(model, X_loc, feature_cols)
        r_loc = predict_pitstop(
            model, X_loc, feature_cols, alpha=1 - coverage, mode="multiclass"
        )
        rec_df_loc = feat_view[["LapNumber"]].copy()
        rec_df_loc["P_NoPit"] = r_loc["probs"][:, 0]
        rec_df_loc["P_SOFT"] = r_loc["probs"][:, 1]
        rec_df_loc["P_MEDIUM"] = r_loc["probs"][:, 2]
        rec_df_loc["P_HARD"] = r_loc["probs"][:, 3]
        rec_df_loc["P_PitAny"] = 1.0 - rec_df_loc["P_NoPit"]
        return rec_df_loc, r_loc

    rec_df, r = cached_value(
        f"compound_rec_v2_{season}_{gp}_{driver}_{coverage}",
        _build_rec,
    )
    current_lap = int(rec_df["LapNumber"].max()) if not rec_df.empty else 0
    horizon_back = 2
    horizon_ahead = 12
    if current_lap > 0:
        focus_start = max(1, current_lap - horizon_back)
        focus_end = current_lap + horizon_ahead
        rec_focus = rec_df[
            (rec_df["LapNumber"] >= focus_start) & (rec_df["LapNumber"] <= focus_end)
        ].copy()
        if len(rec_focus) < 6:
            rec_focus = rec_df.copy()
            focus_start = int(rec_focus["LapNumber"].min())
            focus_end = int(rec_focus["LapNumber"].max())
    else:
        rec_focus = rec_df.copy()
        focus_start = int(rec_focus["LapNumber"].min()) if not rec_focus.empty else 0
        focus_end = int(rec_focus["LapNumber"].max()) if not rec_focus.empty else 0

    best_idx = int(
        rec_df[["P_SOFT", "P_MEDIUM", "P_HARD"]]
        .max(axis=1)
        .idxmax()
    ) if not rec_df.empty else -1
    best_lap = int(rec_df.loc[best_idx, "LapNumber"]) if best_idx >= 0 else 0
    best_compound_col = (
        rec_df.loc[best_idx, ["P_SOFT", "P_MEDIUM", "P_HARD"]].idxmax()
        if best_idx >= 0 else "P_SOFT"
    )
    best_compound = {
        "P_SOFT": "SOFT",
        "P_MEDIUM": "MEDIUM",
        "P_HARD": "HARD",
    }.get(str(best_compound_col), "SOFT")
    best_compound_idx = {"SOFT": 1, "MEDIUM": 2, "HARD": 3}.get(best_compound, 1)
    best_compound_prob = (
        float(rec_df.loc[best_idx, f"P_{best_compound}"]) if best_idx >= 0 else 0.0
    )

    # Viability check: can this compound physically last the remaining laps?
    laps_remaining = max(0, data.total_laps - current_lap)
    circuit_mult = float(
        feat_view["CircuitDegMultiplier"].iloc[-1]
        if not feat_view.empty and "CircuitDegMultiplier" in feat_view.columns
        else 1.0
    )
    _, compound_viable = filter_viable_compounds(best_compound, laps_remaining, circuit_mult)
    if not compound_viable:
        st.warning(
            f"⚠ {best_compound} may not last {laps_remaining} laps at this circuit "
            f"(max ≈ {int(30 / max(circuit_mult, 0.5))}–{int(50 / max(circuit_mult, 0.5))} laps). "
            "Check Plan B compound."
        )

    last_class = int(r["pred_class"][-1]) if len(r["pred_class"]) > 0 else 0
    last_conf  = float(r["confidence"][-1]) if len(r["confidence"]) > 0 else 0.0
    probs_last = r["probs"][-1] if len(r["probs"]) > 0 else [0.0, 0.0, 0.0, 0.0]

    probs_copy = list(probs_last)
    probs_copy[last_class] = 0.0
    second_class      = int(np.argmax(probs_copy))
    delta_to_primary  = float(probs_last[last_class] - probs_last[second_class])

    kpi_row([
        dict(
            label="Recommended Compound",
            value=COMPOUND_NAMES.get(best_compound_idx, "–"),
            unit=f"L{best_lap}" if best_lap > 0 else "lap –",
            tone="accent",
            foot_left="Best candidate lap",
            foot_right=f"p = {best_compound_prob:.0%}",
        ),
        dict(
            label="Best Option Prob",
            value=f"{best_compound_prob:.0%}",
            unit="candidate",
            foot_left=f"{best_compound} at L{best_lap}" if best_lap > 0 else "no lap",
            foot_right="best action in window",
        ),
        dict(
            label="Model Confidence",
            value=f"{last_conf:.2f}",
            unit="margin",
            foot_left="top-1 − top-2",
            foot_right=f"coverage {coverage:.0%}",
        ),
        dict(
            label="Plan B",
            value=COMPOUND_NAMES.get(second_class, "–"),
            unit="runner-up",
            foot_left="Δ to primary",
            foot_right=f"{delta_to_primary:.2f}",
        ),
    ])

    p_nopit  = float(probs_last[0]) if len(probs_last) > 0 else 0.0
    p_soft   = float(probs_last[1]) if len(probs_last) > 1 else 0.0
    p_medium = float(probs_last[2]) if len(probs_last) > 2 else 0.0
    p_hard   = float(probs_last[3]) if len(probs_last) > 3 else 0.0
    st.markdown(
        stat_row_html([
            ("Soft",    f"{p_soft:.0%}"),
            ("Medium",  f"{p_medium:.0%}"),
            ("Hard",    f"{p_hard:.0%}"),
            ("Best", f"{probs_last[last_class]:.0%}"),
        ]),
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        section_card_open(
            "Best Pit Option by Lap",
            "bar = best pit option · color = compound · dashed = no pit",
        )
        try:
            fig4 = cached_figure(
                f"compound_best_option_{season}_{gp}_{driver}_{coverage}_{focus_start}_{focus_end}",
                lambda: build_best_option_timeline(rec_focus, action_threshold),
            )
            st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                f"Focus window: L{focus_start}–L{focus_end} around current lap L{current_lap}. "
                f"Action threshold {action_threshold:.0%} · coverage {coverage:.0%}."
            )
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()
    with col_b:
        section_card_open("Pit vs No Pit", "Support chart; primary pit-timing call lives in PT PROB tab")
        try:
            fig_pvn = cached_figure(
                f"compound_pvn_{season}_{gp}_{driver}_{coverage}_{focus_start}_{focus_end}",
                lambda: build_pit_vs_nopit_chart(rec_focus, action_threshold),
            )
            st.plotly_chart(
                fig_pvn,
                use_container_width=True,
                config={"displayModeBar": False},
            )
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()

    col_c, col_d = st.columns(2)
    with col_c:
        section_card_open("Top Strategy Options", "Highest-probability pit plans")
        top = rec_focus[["LapNumber", "P_SOFT", "P_MEDIUM", "P_HARD"]].copy()
        top["BestCompound"] = top[["P_SOFT", "P_MEDIUM", "P_HARD"]].idxmax(axis=1)
        top["BestProb"] = top[["P_SOFT", "P_MEDIUM", "P_HARD"]].max(axis=1)
        top["BestCompound"] = top["BestCompound"].map(
            {"P_SOFT": "SOFT", "P_MEDIUM": "MEDIUM", "P_HARD": "HARD"}
        )
        top = top.sort_values("BestProb", ascending=False).head(3)
        top["LapNumber"] = top["LapNumber"].astype("Int64")
        st.dataframe(
            top.rename(columns={"LapNumber": "Lap", "BestProb": "Probability", "BestCompound": "Compound"})
            [["Lap", "Compound", "Probability"]]
            .style.format({"Probability": "{:.0%}"}),
            use_container_width=True,
            hide_index=True,
        )
        section_card_close()
    with col_d:
        with st.expander("Supporting — Stint Length Forecast", expanded=False):
            section_card_open("Stint Length Forecast", "Expected laps before cliff · per compound")
            try:
                fig5 = cached_figure(
                    f"compound_stint_forecast_{season}_{gp}",
                    lambda: build_stint_forecast(data),
                )
                st.plotly_chart(fig5, use_container_width=True, config={"displayModeBar": False})
            except (KeyError, ValueError) as e:
                safe_warn("Chart error", e)
            section_card_close()

    with st.expander("Supporting — Full-field Strategy Flow (Sankey)", expanded=False):
        section_card_open(
            "Strategy Flow",
            "Compound transitions across the field · node width = number of drivers",
        )
        try:
            season_s = state.get("season")
            gp_s = state.get("gp")
            fig_sankey2 = cached_figure(
                f"compound_sankey_{season_s}_{gp_s}",
                lambda: build_compound_sankey(data),
            )
            st.plotly_chart(fig_sankey2, use_container_width=True, config={"displayModeBar": False})
        except (KeyError, ValueError) as e:
            safe_warn("Sankey error", e)
        section_card_close()

    section_card_open(
        "What Drives This Call",
        "Latest-lap signals that push toward PIT (+) or STAY (-)",
    )
    signal_df = _driver_signal_scores(feat_view)
    st.plotly_chart(
        _build_drivers_call_chart(signal_df),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    if not signal_df.empty:
        lead = signal_df.iloc[-1]
        direction = "PIT" if float(lead["Score"]) >= 0 else "STAY OUT"
        st.caption(f"Main driver: {lead['Factor']} → {direction}.")
    section_card_close()
