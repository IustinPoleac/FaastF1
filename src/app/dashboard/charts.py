"""Plotly chart builders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import KF_CLIFF_THRESHOLD, PIT_WINDOW
from src.data.processor import (
    prepare_X_y, prepare_X_y_multiclass,
)
from src.utils.helpers import ensure_lap_time_seconds

from .models import (
    align_X_to_model, load_xgb_binary, load_xgb_multi, load_bilstm,
    validate_feature_alignment,
)
from .session import SessionData
from .theme import (
    COLORS, COMPOUND_COLOR, TEAM_COLORS,
    apply_theme, hex_to_rgba, compound_pattern, empty_fig,
)


# ─── Tyre degradation scatter ─────────────────────────────────────────────

def build_degradation_scatter(data: SessionData, driver: str) -> go.Figure:
    laps = ensure_lap_time_seconds(data.kf_df.copy())
    tyre_col = "TyreLife" if "TyreLife" in laps.columns else "TyreAge"
    laps = laps.dropna(subset=["LapTimeSeconds", tyre_col, "Compound"])

    fig = go.Figure()

    if driver == "All":
        for compound, color in COMPOUND_COLOR.items():
            sub = laps[laps["Compound"] == compound]
            if len(sub) < 5:
                continue
            sub = sub.copy()
            sub["AgeBin"] = sub[tyre_col].astype(int)
            grp = sub.groupby("AgeBin")["LapTimeSeconds"]
            stats = pd.DataFrame({
                "median": grp.median(),
                "q25":    grp.quantile(0.25),
                "q75":    grp.quantile(0.75),
                "count":  grp.count(),
            }).reset_index().rename(columns={"AgeBin": "age"})
            stats = stats[stats["count"] >= 3].sort_values("age")
            if stats.empty:
                continue

            fig.add_trace(go.Scatter(
                x=pd.concat([stats["age"], stats["age"].iloc[::-1]]),
                y=pd.concat([stats["q75"], stats["q25"].iloc[::-1]]),
                fill="toself", fillcolor=hex_to_rgba(color, 0.13),
                line=dict(width=0), showlegend=False, hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=stats["age"], y=stats["median"],
                mode="lines", name=compound,
                line=dict(color=color, width=2.5),
                showlegend=False,
                hovertemplate=(
                    f"<b>{compound}</b><br>"
                    "Tyre age: %{x} laps<br>"
                    "Median lap: %{y:.3f}s<br>"
                    "n=%{customdata}<extra></extra>"
                ),
                customdata=stats["count"].values,
            ))
    else:
        drv_laps = laps[laps["Driver"] == driver]
        for compound, color in COMPOUND_COLOR.items():
            sub = drv_laps[drv_laps["Compound"] == compound]
            if sub.empty:
                continue
            # One trace per stint: sorting every lap by tyre age merges pit cycles — the polyline
            # jumps between “worn tyre” and “fresh stint” laps → jagged sawtooth across sessions.
            groups = (
                list(sub.groupby("Stint", sort=True))
                if "Stint" in sub.columns
                else [(None, sub)]
            )
            for _, sub_st in groups:
                sub_s = sub_st.sort_values(tyre_col)
                tx = sub_s[tyre_col].to_numpy(dtype=float)
                yt = sub_s["LapTimeSeconds"].to_numpy(dtype=float)

                ty_line: np.ndarray | None = None
                if "KF_BasePace" in sub_s.columns and "KF_DegRate" in sub_s.columns:
                    bp = sub_s["KF_BasePace"].to_numpy(dtype=float)
                    dr = sub_s["KF_DegRate"].to_numpy(dtype=float)
                    proj = bp + dr * tx
                    if np.sum(np.isfinite(proj)) >= 2:
                        ty_line = proj

                if ty_line is None and len(sub_s) >= 2:
                    ty_line = yt

                if ty_line is None or len(tx) < 2:
                    continue

                # ±1σ confidence band from Kalman residuals (observed − predicted)
                if "KF_Residual" in sub_s.columns:
                    sigma = float(sub_s["KF_Residual"].dropna().std())
                    if np.isfinite(sigma) and sigma > 0.01:
                        upper = ty_line + sigma
                        lower = ty_line - sigma
                        fig.add_trace(go.Scatter(
                            x=np.concatenate([tx, tx[::-1]]),
                            y=np.concatenate([upper, lower[::-1]]),
                            fill="toself",
                            fillcolor=hex_to_rgba(color, 0.10),
                            line=dict(width=0),
                            showlegend=False,
                            hoverinfo="skip",
                            legendgroup=compound,
                        ))

                fig.add_trace(go.Scatter(
                    x=tx, y=ty_line, mode="lines",
                    name=compound,
                    line=dict(color=color, width=1.5),
                    showlegend=False,
                    legendgroup=compound,
                ))

        cliff = (
            drv_laps[drv_laps["KF_DegCliff"] == 1]
            if "KF_DegCliff" in drv_laps.columns
            else drv_laps.iloc[:0]
        )
        if not cliff.empty and "LapTimeSeconds" in cliff.columns:
            y_cliff = float(cliff["LapTimeSeconds"].median())
            fig.add_hline(
                y=y_cliff,
                line_dash="dash",
                line_color="orange",
                line_width=1,
                opacity=0.75,
            )

    fig.update_layout(xaxis_title="Tyre age (laps)", yaxis_title="Lap time (s)")
    fig = apply_theme(fig, height=420)
    fig.update_layout(showlegend=False)
    return fig


# ─── Kalman rate chart ────────────────────────────────────────────────────

def build_kf_rate_chart(data: SessionData, driver: str, current_lap: int = 0) -> go.Figure:
    kf_full = data.kf_df.copy().sort_values("LapNumber")

    fig = go.Figure()

    if driver == "All":
        kf = kf_full.dropna(subset=["KF_DegRate"])
        for compound, color in COMPOUND_COLOR.items():
            sub = kf[kf["Compound"] == compound]
            if len(sub) < 3:
                continue
            grp = sub.groupby("LapNumber")["KF_DegRate"]
            stats = pd.DataFrame({
                "mean":  grp.mean(),
                "std":   grp.std().fillna(0),
                "count": grp.count(),
            }).reset_index()
            stats = stats[stats["count"] >= 2].sort_values("LapNumber")
            if stats.empty:
                continue
            stats["upper"] = stats["mean"] + stats["std"]
            stats["lower"] = stats["mean"] - stats["std"]

            fig.add_trace(go.Scatter(
                x=pd.concat([stats["LapNumber"], stats["LapNumber"].iloc[::-1]]),
                y=pd.concat([stats["upper"], stats["lower"].iloc[::-1]]),
                fill="toself", fillcolor=hex_to_rgba(color, 0.13),
                line=dict(width=0), showlegend=False, hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=stats["LapNumber"], y=stats["mean"],
                mode="lines", name=compound,
                line=dict(color=color, width=2.5),
                showlegend=False,
                hovertemplate=(
                    f"<b>{compound}</b> Lap %{{x}}<br>"
                    "Mean deg rate: %{y:.3f} s/lap<extra></extra>"
                ),
            ))
    else:
        tyre_col = "TyreLife" if "TyreLife" in kf_full.columns else "TyreAge"
        drv_kf = kf_full[kf_full["Driver"] == driver]
        for compound, color in COMPOUND_COLOR.items():
            sub_all = drv_kf[drv_kf["Compound"] == compound].sort_values("LapNumber")
            if sub_all.empty:
                continue
            groups = (
                list(sub_all.groupby("Stint", sort=True))
                if "Stint" in sub_all.columns
                else [(None, sub_all)]
            )
            for _, sub in groups:
                if len(sub) < 2:
                    continue
                rates = sub["KF_DegRate"]
                if rates.notna().sum() >= 2:
                    series = rates.astype(float)
                elif tyre_col in sub.columns:
                    dt = sub["LapTimeSeconds"].diff()
                    da = sub[tyre_col].diff().replace(0, np.nan)
                    series = dt / da
                    if series.notna().sum() < 2:
                        continue
                else:
                    continue
                smoothed = series.rolling(5, min_periods=1, center=True).mean()
                fig.add_trace(go.Scatter(
                    x=sub["LapNumber"], y=smoothed,
                    mode="lines", name=compound,
                    line=dict(color=color, width=2),
                    showlegend=False,
                    legendgroup=compound,
                    hovertemplate=(
                        f"<b>{compound}</b> Lap %{{x}}<br>"
                        "Deg rate: %{y:.3f} s/lap<extra></extra>"
                    ),
                ))

    fig.add_hline(
        y=KF_CLIFF_THRESHOLD, line_dash="dash",
        line_color="orange", line_width=1,
    )
    if current_lap > 0:
        fig.add_vline(
            x=current_lap,
            line_color=COLORS["accent"], line_width=1.5, line_dash="solid",
            annotation_text="now",
            annotation_font_color=COLORS["text_3"],
            annotation_position="top right",
        )
        fig.add_vrect(
            x0=current_lap,
            x1=current_lap + PIT_WINDOW,
            fillcolor=hex_to_rgba(COLORS["accent"], 0.08),
            line_width=0,
            layer="below",
            annotation_text=f"±{PIT_WINDOW}L window",
            annotation_position="top left",
            annotation_font_color=COLORS["text_3"],
        )
    fig.update_layout(xaxis_title="Lap", yaxis_title="Kalman deg rate (s/lap)")
    fig = apply_theme(fig, height=320)
    fig.update_layout(showlegend=False)
    return fig


# ─── Pit probability bars ─────────────────────────────────────────────────

def build_pit_probability_bars(
    feat_view: pd.DataFrame,
    model_key: str, alpha: float, actual_pit_laps: list[int] | None = None,
) -> tuple[go.Figure, dict]:
    from src.models.pitstop import predict_with_uncertainty

    if model_key == "XGB · Compound":
        X, _, feature_cols = prepare_X_y_multiclass(feat_view)
        model = load_xgb_multi()
        if model is None:
            return go.Figure(), {}
        ok, msg = validate_feature_alignment(model, feature_cols)
        if not ok:
            raise ValueError(msg)
        X, feature_cols = align_X_to_model(model, X, feature_cols)
        r = predict_with_uncertainty(model, X, alpha=1 - alpha, mode="multiclass")
        probs = r["probs"][:, 1:].max(axis=1)
        confidence = r["confidence"]
    elif model_key == "XGB · Binary":
        X, _, feature_cols = prepare_X_y(feat_view)
        model = load_xgb_binary()
        if model is None:
            return go.Figure(), {}
        ok, msg = validate_feature_alignment(model, feature_cols)
        if not ok:
            raise ValueError(msg)
        X, feature_cols = align_X_to_model(model, X, feature_cols)
        r = predict_with_uncertainty(model, X, alpha=1 - alpha)
        probs = r["probs"][:, 1]
        confidence = r["confidence"]
    else:
        X, _, feature_cols = prepare_X_y(feat_view)
        model = load_bilstm(len(feature_cols))
        if model is None:
            return go.Figure(), {}
        import torch
        from src.models.pitstop_lstm import LapSequenceDataset
        dataset = LapSequenceDataset(feat_view, feature_cols)
        loader = torch.utils.data.DataLoader(dataset, batch_size=256)
        model.eval()
        raw = []
        with torch.no_grad():
            for Xb, _ in loader:
                raw.extend(torch.sigmoid(model(Xb)).numpy())
        probs = np.array(raw)
        confidence = np.abs(probs - 0.5) * 2
        feat_view = feat_view.iloc[-len(probs):].copy()
        r = {"threshold": 0.5}

    if len(probs) != len(feat_view):
        feat_view = feat_view.iloc[-len(probs):].copy()

    prob_df = feat_view[["Driver", "LapNumber", "Compound"]].copy()
    prob_df["P"] = probs
    prob_df["Conf"] = confidence
    prob_df["WillPitInN"] = feat_view.get(
        "WillPitInN", pd.Series(0, index=feat_view.index)
    ).values
    actual_lap_set = set(actual_pit_laps or [])
    actual_pits = prob_df[prob_df["LapNumber"].isin(actual_lap_set)]
    predicted_pits = prob_df[prob_df["P"] >= alpha]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=prob_df["LapNumber"],
        y=prob_df["P"],
        mode="lines",
        name="P(pit)",
        line=dict(color=COLORS["accent"], width=2.4),
        fill="tozeroy",
        fillcolor=hex_to_rgba(COLORS["accent"], 0.20),
        customdata=np.stack([prob_df["P"].values, prob_df["Compound"].values], axis=-1),
        hovertemplate=(
            "Lap %{x}<br>"
            "P(pit): %{customdata[0]:.0%}<br>"
            "Compound: %{customdata[1]}<extra></extra>"
        ),
        error_y=dict(
            type="data",
            array=((1 - prob_df["Conf"]) * 0.12).values,
            visible=True,
            color="rgba(200,200,200,0.35)",
        ),
    ))
    # Set y-axis ceiling dynamically so the area remains legible for both
    # low-probability and high-probability phases.
    data_peak = float(prob_df["P"].max()) if not prob_df.empty else 0.0
    y_ceil = max(data_peak * 1.35, alpha + 0.08, 0.15)
    # Keep markers slightly above the area top while staying inside axis cap.
    marker_y = min(y_ceil * 1.03, 1.10)
    y_range  = [0, min(y_ceil, 1.15)]

    if not predicted_pits.empty:
        fig.add_trace(go.Scatter(
            x=predicted_pits["LapNumber"], y=[marker_y] * len(predicted_pits),
            mode="markers", name="Predicted pit window",
            marker=dict(symbol="triangle-up", size=9, color=COLORS["accent"]),
            hovertemplate="Predicted window · L%{x}<extra></extra>",
        ))

    if not actual_pits.empty:
        fig.add_trace(go.Scatter(
            x=actual_pits["LapNumber"], y=[marker_y] * len(actual_pits),
            mode="markers", name="Actual selected-driver pit",
            marker=dict(symbol="diamond", size=10, color=COLORS["accent"]),
        ))
    threshold = alpha
    fig.add_hline(
        y=threshold, line_dash="dash", line_color=COLORS["line"],
        annotation_text=f"{threshold:.0%} threshold",
        annotation_font_color=COLORS["text_2"],
    )
    if not predicted_pits.empty:
        x0 = float(predicted_pits["LapNumber"].min()) - 0.5
        x1 = float(predicted_pits["LapNumber"].max()) + 0.5
        fig.add_vrect(
            x0=x0, x1=x1,
            fillcolor=hex_to_rgba(COLORS["accent"], 0.12),
            line_width=0,
            layer="below",
            annotation_text="predicted window",
            annotation_position="top left",
            annotation_font_color=COLORS["text_2"],
        )

    fig.update_layout(
        xaxis_title="Lap", yaxis_title="P(pit ≤ 3L)",
        yaxis_range=y_range,
    )
    return apply_theme(fig, height=370), {
        "prob_df": prob_df,
        "r": r,
        "probs": probs,
        "actual_pit_laps": sorted(actual_lap_set),
    }


# ─── Pit Window Overlap heatmap ──────────────────────────────────────────────

def build_pit_window_heatmap(feat_df: pd.DataFrame, alpha: float) -> go.Figure:
    """Driver × Lap probability heatmap — shows coordinated pit windows across the field.

    Runs the binary XGBoost model for every driver in feat_df and assembles
    the results into a 2D grid: x=LapNumber, y=Driver, z=P(pit ≤ 3L).
    """
    model = load_xgb_binary()
    if model is None or feat_df.empty or "Driver" not in feat_df.columns:
        return empty_fig(height=420)

    from src.models.pitstop import predict_with_uncertainty

    drivers = sorted(feat_df["Driver"].dropna().unique().tolist())
    all_laps = sorted(feat_df["LapNumber"].dropna().unique().tolist())
    if not drivers or not all_laps:
        return empty_fig(height=420)

    z_matrix = np.full((len(drivers), len(all_laps)), np.nan)
    lap_idx = {lap: i for i, lap in enumerate(all_laps)}

    for di, drv in enumerate(drivers):
        sub = feat_df[feat_df["Driver"] == drv].copy()
        if sub.empty:
            continue
        from src.data.processor import prepare_X_y
        X, _, feature_cols = prepare_X_y(sub)
        X, _ = align_X_to_model(model, X, feature_cols)
        try:
            r = predict_with_uncertainty(model, X, alpha=1 - alpha)
            probs = r["probs"][:, 1]
            laps = sub["LapNumber"].values[-len(probs):]
            for lap, p in zip(laps, probs):
                if lap in lap_idx:
                    z_matrix[di, lap_idx[int(lap)]] = float(p)
        except Exception:
            continue

    # Colorscale: white → yellow → red (neutral → caution → hot)
    colorscale = [
        [0.0,  "rgba(255,255,255,0.04)"],
        [0.3,  "rgba(232,0,45,0.25)"],
        [0.65, "rgba(232,0,45,0.65)"],
        [1.0,  "rgba(255,24,1,1.0)"],
    ]
    fig = go.Figure(go.Heatmap(
        z=z_matrix,
        x=all_laps,
        y=drivers,
        colorscale=colorscale,
        zmin=0.0, zmax=1.0,
        hovertemplate="<b>%{y}</b> · L%{x}<br>P(pit): %{z:.0%}<extra></extra>",
        showscale=True,
        colorbar=dict(
            title="P(pit)", tickformat=".0%",
            tickfont=dict(family="JetBrains Mono", size=10, color=COLORS["text_2"]),
            thickness=12,
        ),
    ))
    fig.add_hline(y=-0.5, line_color=COLORS["line"], line_width=0)  # baseline
    fig.update_layout(
        xaxis_title="Lap",
        yaxis_title="",
        yaxis=dict(tickfont=dict(family="JetBrains Mono", size=10)),
    )
    height = max(340, len(drivers) * 22 + 60)
    return apply_theme(fig, height=height)


# ─── Strategy Gantt ───────────────────────────────────────────────────────

def build_strategy_gantt(data: SessionData) -> go.Figure:
    laps = data.laps
    if laps.empty or "LapNumber" not in laps.columns:
        return empty_fig("No stint data to chart for this race", height=420)

    observed_min_lap = int(laps["LapNumber"].min())
    max_lap = int(laps["LapNumber"].max())
    # If early laps were filtered out (e.g. IsAccurate=False around formation/SC),
    # anchor the timeline to lap 1 for display so the chart starts at race start.
    race_start_lap = 1 if observed_min_lap > 1 else observed_min_lap

    stints = (
        laps.groupby(["Driver", "Stint", "Compound"])
        .agg(StartLap=("LapNumber", "min"), EndLap=("LapNumber", "max"))
        .reset_index()
    )

    stints = stints.sort_values(["Driver", "StartLap"]).copy()
    stints["DisplayStartLap"] = stints["StartLap"]
    first_stint = stints.groupby("Driver").cumcount() == 0
    stints.loc[first_stint, "DisplayStartLap"] = race_start_lap
    stints["NextDisplayStart"] = (
        stints.groupby("Driver")["DisplayStartLap"].shift(-1).fillna(max_lap + 1)
    )
    stints["DisplayEndLap"] = stints["NextDisplayStart"] - 1
    stints["BarWidth"] = stints["NextDisplayStart"] - stints["DisplayStartLap"]

    if "Position" in laps.columns:
        final_pos = (
            laps.sort_values("LapNumber")
            .groupby("Driver")["Position"]
            .last()
            .sort_values()
        )
        drivers_order = final_pos.index.tolist()[::-1]
    else:
        drivers_order = sorted(stints["Driver"].unique().tolist(), reverse=True)

    fig = go.Figure()

    for compound, color in COMPOUND_COLOR.items():
        sub = stints[stints["Compound"] == compound]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            name=compound,
            x=sub["BarWidth"],
            y=sub["Driver"],
            base=sub["DisplayStartLap"] - 1,
            orientation="h",
            marker=dict(
                color=color, opacity=0.92, line=dict(width=0),
                pattern=dict(shape=compound_pattern(compound), fgopacity=0.35,
                             size=6, solidity=0.30),
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"{compound}<br>"
                "L%{base:.0f} → L%{customdata[0]:.0f}"
                " · %{customdata[1]:.0f} laps<extra></extra>"
            ),
            customdata=sub[["DisplayEndLap", "BarWidth"]].values,
        ))

    # Team-coloured driver strip on the y-axis with a fixed visual buffer
    # before tyre-compound bars. This improves readability by separating
    # team identity color from stint color encoding.
    bar_start_x = race_start_lap - 1
    strip_width = 0.80
    strip_gap = 0.35
    strip_end_x = bar_start_x - strip_gap
    strip_base_x = strip_end_x - strip_width
    team_strip_x = [strip_base_x] * len(drivers_order)
    team_strip_colors = [TEAM_COLORS.get(d, COLORS["text_3"]) for d in drivers_order]
    # Driver → team name lookup so hovering the strip reveals what it encodes.
    team_of: dict[str, str] = (
        laps.dropna(subset=["Driver"]).groupby("Driver")["Team"].first().to_dict()
        if "Team" in laps.columns else {}
    )
    team_names = [str(team_of.get(d, "")) for d in drivers_order]
    has_team_names = any(team_names)
    fig.add_trace(go.Bar(
        x=[strip_width] * len(drivers_order),
        y=drivers_order,
        base=team_strip_x,
        orientation="h",
        marker=dict(color=team_strip_colors, line=dict(width=0)),
        customdata=team_names,
        hovertemplate=(
            "<b>%{y}</b><br>%{customdata}<extra>Team</extra>"
            if has_team_names else "<b>%{y}</b><extra>Team colour</extra>"
        ),
        showlegend=False,
    ))

    height = max(420, len(drivers_order) * 26)
    fig.update_layout(
        barmode="overlay",
        xaxis=dict(
            title="Lap",
            range=[strip_base_x - 0.15, max_lap + 1],
            tickmode="linear", tick0=race_start_lap, dtick=5,
        ),
        yaxis=dict(
            title="",
            categoryorder="array",
            categoryarray=drivers_order,
        ),
        showlegend=False,
        bargap=0.18,
    )
    return apply_theme(fig, height=height)


# ─── Compound Strategy Sankey ────────────────────────────────────────────────

def build_compound_sankey(data: SessionData) -> go.Figure:
    """Sankey diagram: start compound → mid-race compound → finish compound.

    Each driver's sorted stints become a chain of transitions. Link width = number
    of drivers taking that transition. Shows the dominant strategic routes at a glance.
    """
    laps = data.laps
    fig_empty = empty_fig("Not enough stint transitions to chart", height=340)
    if laps.empty or "Compound" not in laps.columns or "Stint" not in laps.columns:
        return fig_empty

    # Build per-driver stint sequences (sorted by stint number).
    drv_sequences: dict[str, list[str]] = {}
    for drv, grp in laps.groupby("Driver"):
        seq = (
            grp.sort_values("Stint")
            .drop_duplicates("Stint")[["Stint", "Compound"]]
            .dropna(subset=["Compound"])["Compound"]
            .tolist()
        )
        if len(seq) >= 2:
            drv_sequences[str(drv)] = seq

    if not drv_sequences:
        return fig_empty

    # Collect all transitions and count them.
    transition_counts: dict[tuple[str, str], int] = {}
    max_stints = max(len(s) for s in drv_sequences.values())
    # Label each stint position to distinguish "SOFT in stint 1" from "SOFT in stint 2".
    labeled_transitions: dict[tuple[str, str], int] = {}
    for seq in drv_sequences.values():
        for i in range(len(seq) - 1):
            src = f"S{i+1}·{seq[i]}"
            tgt = f"S{i+2}·{seq[i+1]}"
            key = (src, tgt)
            labeled_transitions[key] = labeled_transitions.get(key, 0) + 1

    if not labeled_transitions:
        return fig_empty

    # Build node list.
    all_nodes = sorted({n for pair in labeled_transitions for n in pair})
    node_idx = {n: i for i, n in enumerate(all_nodes)}

    compound_base = {
        "SOFT": COLORS["soft"], "MEDIUM": COLORS["medium"],
        "HARD": COLORS["hard"], "INTERMEDIATE": COLORS["inter"], "WET": COLORS["wet"],
    }

    def _node_color(label: str) -> str:
        compound = label.split("·", 1)[-1] if "·" in label else label
        return compound_base.get(compound.upper(), COLORS["text_3"])

    node_colors = [_node_color(n) for n in all_nodes]
    link_sources = [node_idx[s] for s, _ in labeled_transitions]
    link_targets = [node_idx[t] for _, t in labeled_transitions]
    link_values  = list(labeled_transitions.values())
    link_colors  = [hex_to_rgba(_node_color(s), 0.45) for s, _ in labeled_transitions]

    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(
            pad=14, thickness=18,
            label=all_nodes,
            color=node_colors,
            line=dict(color="rgba(0,0,0,0)", width=0),
            hovertemplate="%{label}<br>Drivers: %{value}<extra></extra>",
        ),
        link=dict(
            source=link_sources, target=link_targets, value=link_values,
            color=link_colors,
            hovertemplate="%{source.label} → %{target.label}<br>%{value} drivers<extra></extra>",
        ),
    ))
    fig.update_layout(
        font=dict(family="JetBrains Mono", size=10, color=COLORS["text_2"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=340,
    )
    return fig


# ─── Compound stacked bars ────────────────────────────────────────────────

def build_compound_stacked_bars(
    data: SessionData,
    feat_view: pd.DataFrame,
    alpha: float,
    rec_df: pd.DataFrame | None = None,
    best_lap: int | None = None,
) -> go.Figure:
    model = load_xgb_multi()
    if rec_df is None:
        if model is None or feat_view.empty:
            return empty_fig(height=320)
        from src.models.pitstop import predict_with_uncertainty
        X, _, feature_cols = prepare_X_y_multiclass(feat_view)
        X, feature_cols = align_X_to_model(model, X, feature_cols)
        r = predict_with_uncertainty(model, X, alpha=1 - alpha, mode="multiclass")
        rec_df = feat_view[["LapNumber"]].copy()
        rec_df["P_NoPit"] = r["probs"][:, 0]
        rec_df["P_SOFT"] = r["probs"][:, 1]
        rec_df["P_MEDIUM"] = r["probs"][:, 2]
        rec_df["P_HARD"] = r["probs"][:, 3]
    if rec_df.empty:
        return empty_fig(height=320)

    fig = go.Figure()
    # Show NoPit as a faint grey baseline so users can see where the model
    # is confident no pit will happen.
    fig.add_trace(go.Bar(
        name="No pit", x=rec_df["LapNumber"], y=rec_df["P_NoPit"],
        marker_color=hex_to_rgba(COLORS["text_3"], 0.45),
    ))
    for compound, col, color in [
        ("SOFT",   "P_SOFT",   COLORS["soft"]),
        ("MEDIUM", "P_MEDIUM", COLORS["medium"]),
        ("HARD",   "P_HARD",   COLORS["hard"]),
    ]:
        fig.add_trace(go.Bar(
            name=compound, x=rec_df["LapNumber"], y=rec_df[col],
            marker=dict(color=color,
                        pattern=dict(shape=compound_pattern(compound),
                                     fgopacity=0.35, size=6, solidity=0.30)),
        ))
    fig.update_layout(
        barmode="stack",
        xaxis_title="Candidate lap", yaxis_title="P(compound)",
        yaxis_range=[0, 1.0],
    )
    if best_lap is not None and best_lap > 0:
        fig.add_vline(
            x=best_lap,
            line_dash="dot",
            line_color=COLORS["accent"],
            annotation_text=f"best L{best_lap}",
            annotation_font_color=COLORS["text_2"],
        )
        fig.add_vrect(
            x0=best_lap - 1.5,
            x1=best_lap + 1.5,
            fillcolor=hex_to_rgba(COLORS["accent"], 0.12),
            line_width=0,
            layer="below",
        )
    return apply_theme(fig, height=320)


def build_best_option_timeline(
    rec_df: pd.DataFrame,
    action_threshold: float,
    show_no_pit: bool = True,
) -> go.Figure:
    fig = go.Figure()
    if rec_df.empty:
        return apply_theme(fig, height=340)

    pit_cols = ["P_SOFT", "P_MEDIUM", "P_HARD"]
    cmp_map = {"P_SOFT": "SOFT", "P_MEDIUM": "MEDIUM", "P_HARD": "HARD"}
    color_map = {
        "SOFT": COLORS["soft"],
        "MEDIUM": COLORS["medium"],
        "HARD": COLORS["hard"],
    }

    best_col = rec_df[pit_cols].idxmax(axis=1)
    best_cmp = best_col.map(cmp_map)
    best_prob = rec_df[pit_cols].max(axis=1)
    runner_up = rec_df[pit_cols].apply(
        lambda row: row.nlargest(2).iloc[-1] if len(row) >= 2 else row.max(), axis=1
    )
    best_lap_idx = int(best_prob.idxmax())
    best_lap = int(rec_df.loc[best_lap_idx, "LapNumber"])

    bar_colors = [color_map.get(c, COLORS["text_3"]) for c in best_cmp]
    bar_patterns = [compound_pattern(c) for c in best_cmp]
    fig.add_trace(go.Bar(
        x=rec_df["LapNumber"],
        y=best_prob,
        marker=dict(color=bar_colors,
                    pattern=dict(shape=bar_patterns, fgopacity=0.35, size=6, solidity=0.30)),
        name="Best pit option",
        customdata=np.stack(
            [
                best_cmp.values,
                rec_df["P_NoPit"].values,
                runner_up.values,
            ],
            axis=-1,
        ),
        hovertemplate=(
            "Lap %{x}<br>"
            "Best option: %{customdata[0]}<br>"
            "P(best pit): %{y:.0%}<br>"
            "P(no pit): %{customdata[1]:.0%}<br>"
            "Runner-up: %{customdata[2]:.0%}<extra></extra>"
        ),
    ))

    if show_no_pit:
        fig.add_trace(go.Scatter(
            x=rec_df["LapNumber"],
            y=rec_df["P_NoPit"],
            mode="lines",
            name="No pit",
            yaxis="y2",
            line=dict(color=hex_to_rgba(COLORS["text_3"], 0.9), width=2, dash="dash"),
            hovertemplate="Lap %{x}<br>P(no pit): %{y:.0%}<extra></extra>",
        ))

    fig.add_hline(
        y=action_threshold, line_dash="dash", line_color=COLORS["line"],
        annotation_text=f"{action_threshold:.0%} action threshold",
        annotation_font_color=COLORS["text_2"],
    )

    win = rec_df.loc[best_prob >= action_threshold, "LapNumber"]
    if not win.empty:
        fig.add_vrect(
            x0=float(win.min()) - 0.5,
            x1=float(win.max()) + 0.5,
            fillcolor=hex_to_rgba(COLORS["accent"], 0.10),
            line_width=0,
            layer="below",
            annotation_text="recommended window",
            annotation_position="top left",
            annotation_font_color=COLORS["text_2"],
        )

    fig.add_vline(
        x=best_lap,
        line_dash="dot",
        line_color=COLORS["accent"],
        annotation_text=f"best L{best_lap}",
        annotation_font_color=COLORS["text_2"],
    )
    fig.update_layout(
        xaxis_title="Candidate lap",
        yaxis_title="Best pit probability",
        yaxis_range=[
            0,
            min(
                1.0,
                max(
                    float(best_prob.max()) * 1.35,
                    action_threshold + 0.08,
                    0.15,
                ),
            ),
        ],
        yaxis2=dict(
            overlaying="y",
            side="right",
            range=[0, 1.0],
            showgrid=False,
            title="No pit prob",
            visible=show_no_pit,
        ),
    )
    return apply_theme(fig, height=340)


# ─── Stint length forecast ────────────────────────────────────────────────

def build_stint_forecast(data: SessionData) -> go.Figure:
    """Estimate typical laps before tyre cliff per compound, field-wide.

    Previously `cliff_lap` was set to the array-offset (0-based index) of the
    first cliff-threshold crossing, so the very first lap crossing → 0 laps.
    Fix: use the tyre-age value at that position. Fallback (no cliff detected)
    uses the maximum observed tyre age for that compound so the bar is always
    a positive, meaningful stint-length estimate.
    """
    kf = data.kf_df.dropna(subset=["KF_DegRate", "Compound"])
    if kf.empty:
        return empty_fig(height=320)

    tyre_col = "TyreLife" if "TyreLife" in kf.columns else (
        "TyreAge" if "TyreAge" in kf.columns else None
    )

    records = []
    for (compound,), group in kf.groupby(["Compound"]):
        sort_col = tyre_col if tyre_col else "LapNumber"
        group = group.sort_values(sort_col)
        rates = group["KF_DegRate"].values
        median_rate = float(np.nanmedian(rates))

        # Skip compounds where the Kalman filter produced no signal.
        if np.isnan(median_rate) or median_rate <= 0:
            continue

        # Find first lap where deg rate jumps above median + threshold (cliff).
        cliff_mask = rates > median_rate + KF_CLIFF_THRESHOLD
        if tyre_col and tyre_col in group.columns:
            ages = group[tyre_col].values
            max_age = float(np.nanmax(ages)) if len(ages) else 0.0
            if np.any(cliff_mask):
                cliff_lap = float(ages[np.where(cliff_mask)[0][0]])
            else:
                cliff_lap = max_age
        else:
            # No tyre-age column: use position count as a proxy.
            max_age = float(len(rates))
            cliff_lap = float(np.where(cliff_mask)[0][0]) if np.any(cliff_mask) else max_age

        if cliff_lap <= 0:
            cliff_lap = max_age

        records.append({
            "Compound": compound,
            "CliffLap": round(cliff_lap, 1),
            "AvgRate": median_rate,
            "Samples": len(group),
        })

    df = pd.DataFrame(records)
    if df.empty:
        return empty_fig(height=320)

    # Display order: SOFT, MEDIUM, HARD
    order = [c for c in ("SOFT", "MEDIUM", "HARD") if c in df["Compound"].values]
    other = [c for c in df["Compound"].values if c not in order]
    df = df.set_index("Compound").reindex(order + other).dropna().reset_index()

    colors = [COMPOUND_COLOR.get(c, "#888") for c in df["Compound"]]
    patterns = [compound_pattern(c) for c in df["Compound"]]
    fig = go.Figure(go.Bar(
        x=df["Compound"],
        y=df["CliffLap"],
        marker=dict(color=colors,
                    pattern=dict(shape=patterns, fgopacity=0.35, size=6, solidity=0.30)),
        text=df["CliffLap"].apply(lambda v: f"{v:.0f} laps"),
        textposition="outside",
        textfont=dict(family="JetBrains Mono", color=COLORS["text_2"]),
        customdata=df[["AvgRate", "Samples"]].values,
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Laps before cliff: %{y:.0f}<br>"
            "Median KF rate: %{customdata[0]:.3f} s/lap<br>"
            "Laps sampled: %{customdata[1]}<extra></extra>"
        ),
    ))
    fig.update_layout(yaxis_title="Laps before cliff", xaxis_title="Compound")
    return apply_theme(fig, height=320)


def build_pit_vs_nopit_chart(rec_df: pd.DataFrame, action_threshold: float) -> go.Figure:
    fig = go.Figure()
    if rec_df.empty:
        return apply_theme(fig, height=260)
    pit_any = (1.0 - rec_df["P_NoPit"]).clip(lower=0.0, upper=1.0)
    fig.add_trace(go.Scatter(
        x=rec_df["LapNumber"], y=pit_any,
        mode="lines", name="Pit (any compound)",
        line=dict(color=COLORS["accent"], width=2.5),
        hovertemplate="Lap %{x}<br>P(pit): %{y:.0%}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=rec_df["LapNumber"], y=rec_df["P_NoPit"],
        mode="lines", name="No pit", yaxis="y2",
        line=dict(color=hex_to_rgba(COLORS["text_3"], 0.9), width=2, dash="dash"),
        hovertemplate="Lap %{x}<br>P(no pit): %{y:.0%}<extra></extra>",
    ))
    fig.add_hline(
        y=action_threshold,
        line_dash="dash",
        line_color=COLORS["line"],
        annotation_text=f"{action_threshold:.0%} action threshold",
        annotation_font_color=COLORS["text_2"],
    )
    fig.update_layout(
        xaxis_title="Candidate lap",
        yaxis_title="P(pit any)",
        yaxis_range=[
            0,
            min(1.0, max(float(pit_any.max()) * 1.35, action_threshold + 0.08, 0.15)),
        ],
        yaxis2=dict(
            overlaying="y",
            side="right",
            range=[0, 1.0],
            showgrid=False,
            title="P(no pit)",
            visible=True,
        ),
    )
    return apply_theme(fig, height=260)


# ─── Probability River ────────────────────────────────────────────────────

def build_probability_river(
    feat_df: pd.DataFrame,
    alpha: float,
    drivers: list[str] | None = None,
    max_drivers: int = 8,
) -> go.Figure:
    """Per-driver P(pit) river: filled area trace per driver with actual pit markers.

    Each river shows how the model's pit probability evolved over the race.
    Dotted vertical lines mark actual pit stops. Low-opacity fills keep overlapping
    drivers readable. Models disagree = wider spread between traces.
    """
    from src.models.pitstop import predict_with_uncertainty
    from src.data.processor import prepare_X_y

    model = load_xgb_binary()
    if model is None or feat_df.empty or "Driver" not in feat_df.columns:
        return empty_fig(height=380)

    all_drivers = sorted(feat_df["Driver"].dropna().unique().tolist())
    target_drivers = (drivers or all_drivers)[:max_drivers]

    fig = go.Figure()

    for driver in target_drivers:
        d = feat_df[feat_df["Driver"] == driver].sort_values("LapNumber")
        if len(d) < 3:
            continue
        try:
            X, _, feature_cols = prepare_X_y(d)
            X, _ = align_X_to_model(model, X, feature_cols)
            r = predict_with_uncertainty(model, X, alpha=1 - alpha)
            probs = r["probs"][:, 1]
            laps = d["LapNumber"].values[-len(probs):]
        except Exception:
            continue

        color = TEAM_COLORS.get(driver, COLORS["text_3"])

        fig.add_trace(go.Scatter(
            x=laps,
            y=probs,
            fill="tozeroy",
            fillcolor=hex_to_rgba(color, 0.12),
            line=dict(color=color, width=1.8),
            name=driver,
            legendgroup=driver,
            hovertemplate=f"<b>{driver}</b> L%{{x}}<br>P(pit): %{{y:.0%}}<extra></extra>",
        ))

        # Actual pit stop markers (Stint increment = pit happened)
        if "Stint" in d.columns:
            pit_laps = d[d["Stint"].diff() > 0]["LapNumber"].tolist()
            for lap in pit_laps:
                fig.add_vline(
                    x=lap,
                    line_dash="dot",
                    line_color=color,
                    line_width=1.2,
                    opacity=0.55,
                )

    fig.add_hline(
        y=alpha,
        line_dash="dash",
        line_color=COLORS["line"],
        annotation_text=f"{alpha:.0%} threshold",
        annotation_font_color=COLORS["text_2"],
        annotation_position="top left",
    )
    fig.update_layout(
        xaxis_title="Lap",
        yaxis_title="P(pit ≤ 3L)",
        yaxis_range=[0, 1.05],
        showlegend=True,
    )
    return apply_theme(fig, height=380)


# ─── SHAP bars ────────────────────────────────────────────────────────────

def stratified_shap_sample(X: np.ndarray, y: np.ndarray, sample_size: int) -> np.ndarray:
    if len(X) <= sample_size:
        return X
    rng = np.random.default_rng(42)
    pit_idx = np.where(y == 1)[0]
    nopit_idx = np.where(y == 0)[0]
    n_pit = min(len(pit_idx), sample_size // 2)
    n_nopit = min(len(nopit_idx), sample_size - n_pit)
    idx = np.concatenate([
        rng.choice(pit_idx, n_pit, replace=False),
        rng.choice(nopit_idx, n_nopit, replace=False),
    ])
    return X[idx]


def build_shap_bars(
    data: SessionData, feat_view: pd.DataFrame, scope: str,
    sample_size: int, shap_vals: np.ndarray | None = None,
    feature_cols: list[str] | None = None,
) -> go.Figure:
    """If shap_vals + feature_cols are pre-computed, reuse them; otherwise compute."""
    import shap as shap_lib
    model = load_xgb_binary()
    if model is None or feat_view.empty:
        return empty_fig(height=360)

    if shap_vals is None or feature_cols is None:
        X, y, feature_cols = prepare_X_y(feat_view)
        X, feature_cols = align_X_to_model(model, X, feature_cols)
        sample = stratified_shap_sample(X, y, sample_size)
        explainer = shap_lib.TreeExplainer(model)
        shap_vals = explainer.shap_values(sample)

    if scope == "global":
        mean_abs = np.abs(shap_vals).mean(axis=0)
        order = np.argsort(mean_abs)[-12:]
        from .theme import display_name
        fig = go.Figure(go.Bar(
            x=mean_abs[order],
            y=[display_name(feature_cols[i]) for i in order],
            orientation="h",
            marker_color=COLORS["accent"],
        ))
        fig.update_layout(xaxis_title="Overall importance", yaxis_title="")
    else:
        last_shap = shap_vals[-1]
        order = np.argsort(np.abs(last_shap))[-12:]
        colors = [COLORS["accent"] if v > 0 else COLORS["stay"] for v in last_shap[order]]
        from .theme import display_name
        fig = go.Figure(go.Bar(
            x=last_shap[order],
            y=[display_name(feature_cols[i]) for i in order],
            orientation="h",
            marker_color=colors,
        ))
        fig.add_vline(x=0, line_color=COLORS["line"])
        fig.update_layout(xaxis_title="Influence on pit decision  (red → PIT · teal → STAY)", yaxis_title="")

    return apply_theme(fig, height=360)
