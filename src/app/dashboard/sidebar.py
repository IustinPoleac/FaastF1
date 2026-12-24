"""Sidebar — session selector, model picker, filters."""

from __future__ import annotations

import datetime
import streamlit as st

from src.data.processor import get_feature_columns
from .session import get_race_schedule

LATEST_SEASON = datetime.date.today().year

# Shown on the empty-state splash screen before any race is loaded.
RECENT_RACES: list[tuple[int, str]] = [
    (2024, "Abu Dhabi Grand Prix"),
    (2024, "Las Vegas Grand Prix"),
    (2024, "São Paulo Grand Prix"),
    (2024, "United States Grand Prix"),
    (2024, "Singapore Grand Prix"),
    (2023, "Monaco Grand Prix"),
    (2023, "British Grand Prix"),
    (2022, "Italian Grand Prix"),
]

# Display label + tooltip per model. Keys are the internal model identifiers
# matched in charts.build_pit_probability_bars — do NOT rename the keys.
_MODEL_LABELS = {
    "XGB · Binary":   "Pit?",
    "XGB · Compound": "Tyre?",
    "BiLSTM":         "Trend",
}
_MODEL_HELP = {
    "XGB · Binary":   "Pit? — will this driver pit in the next 3 laps? (gradient-boosted model)",
    "XGB · Compound": "Tyre? — which compound the driver is likely to fit next (gradient-boosted)",
    "BiLSTM":         "Trend — reads the last 10 laps as a sequence to spot momentum (BiLSTM neural net)",
}
_MODEL_KEYS = list(_MODEL_LABELS.keys())


def render_sidebar(xgb_binary, xgb_multi) -> dict:
    with st.sidebar:

        # ── Header ────────────────────────────────────────────────────────────
        st.markdown("""
        <div class="f1-header">
          <div class="f1-logo-box"><span>F</span></div>
          <div class="f1-brand">
            <div class="f1-brand-name">Faast<em>F1</em></div>
            <div class="f1-brand-sub">Strategy Terminal · 3.0</div>
          </div>
        </div>
        <hr class="f1-header-divider">
        """, unsafe_allow_html=True)

        # ── Season ────────────────────────────────────────────────────────────
        st.markdown('<p class="f1-label">Season</p>', unsafe_allow_html=True)
        season_options = list(range(2018, LATEST_SEASON + 1))
        st.session_state.setdefault("season_select", LATEST_SEASON)
        season = st.selectbox(
            "Season", season_options,
            key="season_select",
            label_visibility="collapsed",
        )

        # ── Race ──────────────────────────────────────────────────────────────
        st.markdown('<p class="f1-label">Race</p>', unsafe_allow_html=True)
        race_list = get_race_schedule(season)
        prev_gp   = st.session_state.get("gp_select_value")
        if st.session_state.get("gp_select") not in race_list:
            st.session_state["gp_select"] = prev_gp if prev_gp in race_list else race_list[0]
        gp = st.selectbox("Race", race_list, key="gp_select", label_visibility="collapsed")
        st.session_state["gp_select_value"] = gp

        # ── Driver ────────────────────────────────────────────────────────────
        st.markdown('<p class="f1-label">Driver</p>', unsafe_allow_html=True)
        drivers_loaded  = st.session_state.get("drivers") or []
        driver_opts     = ["All"] + drivers_loaded
        prev_driver     = st.session_state.get("driver_value", "All")
        if st.session_state.get("driver_select") not in driver_opts:
            st.session_state["driver_select"] = prev_driver if prev_driver in driver_opts else "All"
        driver = st.selectbox("Driver", driver_opts, key="driver_select", label_visibility="collapsed")
        st.session_state["driver_value"] = driver

        # ── Replay lap ────────────────────────────────────────────────────────
        loaded = st.session_state.get("data")
        lap = None
        if loaded is not None and loaded.total_laps > 1:
            st.markdown('<p class="f1-label">Race lap</p>', unsafe_allow_html=True)
            if not 1 <= st.session_state.get("race_lap", 0) <= loaded.total_laps:
                st.session_state["race_lap"] = loaded.total_laps
            lap = st.slider("Race lap", 1, loaded.total_laps, key="race_lap",
                            label_visibility="collapsed",
                            help="Replay the race: every call uses only what was known on this lap.")

        st.markdown('<hr class="f1-divider">', unsafe_allow_html=True)

        # ── Model segmented control ───────────────────────────────────────────
        if "model_select" not in st.session_state:
            st.session_state["model_select"] = _MODEL_KEYS[0]
        model_key = st.session_state["model_select"]
        active_idx = _MODEL_KEYS.index(model_key) + 1  # 1-based for nth-child

        # Emit on every run: Streamlit removes elements a rerun does not repeat,
        # which made the highlight disappear after the first click elsewhere.
        st.markdown(f"""<style>
section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] > div:nth-child({active_idx}) .stButton button {{
  background: var(--c-accent) !important;
  color: #fff !important;
  border-radius: 8px !important;
}}
section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] > div:nth-child({active_idx}) .stButton button:hover {{
  background: var(--c-accent-hot) !important;
  color: #fff !important;
}}
</style>""", unsafe_allow_html=True)

        st.markdown('<p class="f1-label">Model</p>', unsafe_allow_html=True)
        cols = st.columns(3, gap="small")
        for col, key in zip(cols, _MODEL_KEYS):
            with col:
                if st.button(_MODEL_LABELS[key], key=f"seg_{key}",
                             use_container_width=True, help=_MODEL_HELP[key]):
                    st.session_state["model_select"] = key
                    st.rerun()

        st.markdown('<hr class="f1-divider">', unsafe_allow_html=True)

        # ── Advanced (collapsed) ──────────────────────────────────────────────
        # Diagnostics live here, out of the primary chrome: per-model status,
        # feature count, load source, and the inference backend.
        with st.expander("Advanced"):
            st.caption("CONFIDENCE")
            conf = st.slider(
                "Confidence", 80, 99, 90,
                label_visibility="collapsed",
                key="conf_slider",
            ) / 100

            from .inference import api_url as _api_url
            _serve = _api_url()
            n_feats = len(get_feature_columns())
            load_src = st.session_state.get("last_load_source") or "—"
            st.caption(
                f"Pit model: {'OK' if xgb_binary else 'OFF'} · "
                f"Tyre model: {'OK' if xgb_multi else 'OFF'} · {n_feats} features"
            )
            st.caption(
                f"Inference: model API ({_serve}) · auto-fallback to local"
                if _serve else "Inference: in-process model"
            )
            st.caption(f"Load source: {load_src} · FastF1 cache")

        # ── Session summary chip ──────────────────────────────────────────────
        data_obj = st.session_state.get("data")
        if data_obj is not None:
            feat_df = getattr(data_obj, "label_df", None)
            if feat_df is None:
                feat_df = getattr(data_obj, "feat_df", None)
            if feat_df is not None and not feat_df.empty and driver != "All":
                drv_laps = feat_df[feat_df["Driver"] == driver] if "Driver" in feat_df.columns else feat_df
                drv_laps = drv_laps[drv_laps["LapNumber"] <= (lap or 999)]
                cur_lap  = int(drv_laps["LapNumber"].max()) if not drv_laps.empty and "LapNumber" in drv_laps.columns else 0
                compound = drv_laps["Compound"].dropna().iloc[-1] if not drv_laps.empty and "Compound" in drv_laps.columns else "–"
                tyre_age = int(drv_laps["TyreAge"].dropna().iloc[-1]) if not drv_laps.empty and "TyreAge" in drv_laps.columns else 0
                if cur_lap > 0:
                    # Escape data-derived strings (driver/gp/compound come from the
                    # FastF1 feed) before HTML interpolation.
                    import html as _html
                    driver_e   = _html.escape(str(driver))
                    gp_e       = _html.escape(str(gp))
                    season_e   = _html.escape(str(season))
                    compound_e = _html.escape(str(compound))
                    st.markdown(
                        f'<div style="margin:10px 0 4px;padding:8px 14px;'
                        f'background:var(--c-surface-2);border:1px solid var(--c-line);'
                        f'border-left:3px solid var(--c-accent);font-family:\'JetBrains Mono\',monospace;">'
                        f'<div style="font-size:12px;font-weight:700;color:#fff;">'
                        f'{driver_e} · {gp_e} {season_e}</div>'
                        f'<div style="font-size:10px;color:var(--c-text-3);margin-top:2px;">'
                        f'L{cur_lap} · {compound_e} stint age {tyre_age}L</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        # ── Status footer — single line; diagnostics live in Advanced ────────
        models_ok = bool(xgb_binary) and bool(xgb_multi)
        dot_color = "#3AAA3A" if models_ok else "#FF1E40"
        status_text = "Models loaded" if models_ok else "Model missing — see Advanced"
        st.markdown(f"""
        <div class="f1-status">
          <div class="f1-status-row">
            <span style="width:8px;height:8px;border-radius:50%;
                         background:{dot_color};display:inline-block;"
                  aria-label="Model status: {status_text}"></span>
            <span class="f1-status-badge">{status_text}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── New to F1? quick-reference ────────────────────────────────────────
        with st.expander("New to F1? Quick reference"):
            st.markdown("""
**The basics of F1 strategy:**

🟥 **SOFT** — fastest, wears out in ~20 laps
🟨 **MEDIUM** — balanced, lasts ~35 laps
⬜ **HARD** — slowest, can last 50+ laps

Every driver *must* use at least 2 different compounds in a dry race.

**Pit stop** = about 22 s lost, fresh tyres gained.
**Undercut** = pit before the car ahead to jump them.
**Safety Car** = best time to pit (only ~13 s lost).

The **Pit Predictor** tab shows when each driver is likely to stop.
The **AI Strategist** tab lets you ask questions in plain English.
""")

    return {
        "season": season, "gp": gp, "driver": driver,
        "model": model_key, "confidence": conf, "lap": lap,
    }
