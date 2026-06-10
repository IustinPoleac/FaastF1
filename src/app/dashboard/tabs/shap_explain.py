"""Tab 05 — SHAP Explainability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.config import SHAP_SAMPLE_SIZE
from src.data.processor import prepare_X_y
from ..charts import build_shap_bars, stratified_shap_sample
from ..components import kpi_row, section_card_close, section_card_open, safe_warn
from ..models import align_X_to_model, load_xgb_binary
from ..session import SessionData
from ..theme import display_name


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    from ..help import tab_intro, glossary_expander
    tab_intro(
        "Why did the model predict this?",
        "This view opens the model's reasoning — it shows which factors pushed the "
        "prediction toward 'pit' and which pushed toward 'stay out'.",
        "Each bar is a SHAP value: a number measuring how much one factor changed "
        "the final prediction. Longer red bar = stronger push to pit. Longer blue = stronger push to stay.",
    )
    glossary_expander(["SHAP value", "Feature importance", "Pit probability", "XGBoost", "Conformal prediction"])

    model = load_xgb_binary()
    if model is None:
        st.warning("XGBoost binary model not trained. Run: `python src/models/pitstop.py`")
        return

    from src.models.pitstop import predict_with_uncertainty
    X, y, feature_cols = prepare_X_y(feat_view)
    X, feature_cols = align_X_to_model(model, X, feature_cols)
    r = predict_with_uncertainty(model, X, alpha=1 - state["confidence"])

    last_p    = float(r["probs"][-1, 1]) if len(r["probs"]) > 0 else 0.0
    base_rate = float((feat_view.get("WillPitInN", pd.Series(0, dtype=int)) == 1).mean())

    # Cache SHAP computation in session_state — it is deterministic for a given
    # session/driver/model and takes 1-3s; re-running on every tab visit is wasteful.
    _cache_key = (
        f"shap_{state['season']}_{state['gp']}"
        f"_{state['driver']}_{state['model']}"
    )
    if _cache_key in st.session_state:
        shap_vals, feature_cols = st.session_state[_cache_key]
    else:
        with st.spinner("Computing SHAP values…"):
            sample = stratified_shap_sample(X, y, SHAP_SAMPLE_SIZE)
            import shap as shap_lib
            explainer = shap_lib.TreeExplainer(model)
            shap_vals = explainer.shap_values(sample)
        st.session_state[_cache_key] = (shap_vals, feature_cols)

    mean_abs  = np.abs(shap_vals).mean(axis=0)
    mean_shap = shap_vals.mean(axis=0)

    # Most impactful feature overall (highest absolute mean SHAP, direction-agnostic).
    top_idx      = int(np.argmax(mean_abs))
    top_name     = display_name(feature_cols[top_idx]) if top_idx < len(feature_cols) else "–"
    top_val      = float(mean_abs[top_idx])
    top_direction = "→ PIT" if mean_shap[top_idx] >= 0 else "→ STAY"

    # Feature most pushing toward pit (highest positive mean SHAP).
    pit_idx  = int(np.argmax(mean_shap))
    pit_name = display_name(feature_cols[pit_idx]) if pit_idx < len(feature_cols) else "–"
    pit_val  = float(mean_shap[pit_idx])

    # Feature most pushing toward stay (most negative mean SHAP).
    stay_idx  = int(np.argmin(mean_shap))
    stay_name = display_name(feature_cols[stay_idx]) if stay_idx < len(feature_cols) else "–"
    stay_val  = float(mean_shap[stay_idx])

    kpi_row([
        dict(label="Prediction", value=f"{last_p:.2f}", unit="pit ≤ 3L", tone="accent",
             foot_left="Base rate", foot_right=f"{base_rate:.2f}"),
        dict(label="Top Driver", value=top_name, unit=top_direction,
             foot_left="Highest |SHAP|", foot_right=f"{top_val:.3f}"),
        dict(label="Pit Advocate", value=pit_name, unit="→ PIT",
             foot_left="Mean SHAP", foot_right=f"+{pit_val:.3f}"),
        dict(label="Stay Advocate", value=stay_name, unit="→ STAY",
             foot_left="Mean SHAP", foot_right=f"{stay_val:.3f}"),
    ])

    # Plain-language summary: top-3 features by absolute mean SHAP, split by direction.
    ranked = sorted(
        enumerate(mean_shap), key=lambda t: abs(t[1]), reverse=True
    )[:5]
    pit_drivers = [
        (display_name(feature_cols[i]), v)
        for i, v in ranked if v > 0.005 and i < len(feature_cols)
    ]
    stay_drivers = [
        (display_name(feature_cols[i]), v)
        for i, v in ranked if v < -0.005 and i < len(feature_cols)
    ]

    def _fmt(name: str, val: float) -> str:
        sign = "+" if val >= 0 else "−"
        return f"<b>{name}</b> ({sign}{abs(val):.2f})"

    parts = []
    if pit_drivers:
        pit_str = " and ".join(_fmt(n, v) for n, v in pit_drivers[:2])
        parts.append(f"{pit_str} {'push' if len(pit_drivers) > 1 else 'pushes'} toward a pit")
    if stay_drivers:
        stay_str = " and ".join(_fmt(n, v) for n, v in stay_drivers[:2])
        parts.append(f"{stay_str} {'suppress' if len(stay_drivers) > 1 else 'suppresses'} the call")

    if parts:
        summary = ". ".join(parts) + "."
        st.markdown(
            f'<div style="background:var(--c-surface-2);border-left:3px solid var(--c-accent);'
            f'padding:10px 16px;margin:4px 0 14px;font-size:13px;'
            f'color:var(--c-text-2);line-height:1.5;">'
            f'{summary}</div>',
            unsafe_allow_html=True,
        )

    col_a, col_b = st.columns(2)
    with col_a:
        section_card_open("Feature impact · last lap",
                          "What pushed this lap's call · red → PIT · teal → STAY")
        try:
            fig_local = build_shap_bars(
                data, feat_view, scope="local",
                sample_size=SHAP_SAMPLE_SIZE,
                shap_vals=shap_vals, feature_cols=feature_cols,
            )
            st.plotly_chart(fig_local, use_container_width=True,
                            config={"displayModeBar": False})
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()
    with col_b:
        section_card_open("Global importance", "Mean |SHAP| across all laps · top 12")
        try:
            fig_global = build_shap_bars(
                data, feat_view, scope="global",
                sample_size=SHAP_SAMPLE_SIZE,
                shap_vals=shap_vals, feature_cols=feature_cols,
            )
            st.plotly_chart(fig_global, use_container_width=True,
                            config={"displayModeBar": False})
        except (KeyError, ValueError) as e:
            safe_warn("Chart error", e)
        section_card_close()
