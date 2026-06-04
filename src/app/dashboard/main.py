"""
FaastF1 · Strategy Terminal 3.0
Run: streamlit run src/app/dashboard/main.py
"""

import sys
import os

# Ensure project root is on sys.path so absolute imports work when this file
# is run directly via `streamlit run src/app/dashboard/main.py`.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

from src.app.dashboard.models import load_xgb_binary, load_xgb_multi
from src.app.dashboard.session import SessionData
from src.app.dashboard.sidebar import render_sidebar
from src.app.dashboard.theme import get_custom_css, COLORS
from src.app.dashboard.components import race_banner, sc_strip, lap_ruler_html
import src.app.dashboard.tabs as tabs


_KEYBOARD_SHORTCUTS_JS = """
<script>
(function() {
  const TAB_KEY = 'faastf1_active_tab';

  function getTabs() {
    return document.querySelectorAll('button[data-baseweb="tab"]');
  }

  function switchTab(n) {
    const btns = getTabs();
    if (btns[n]) {
      sessionStorage.setItem(TAB_KEY, String(n));
      btns[n].click();
    }
  }

  function restoreTab() {
    const saved = parseInt(sessionStorage.getItem(TAB_KEY) || '0');
    if (saved === 0) return;
    // Poll every 100ms for up to 1.5s. React can override a single programmatic
    // click, so we keep asserting the correct tab until it sticks.
    let attempts = 0;
    const retry = setInterval(() => {
      const btns = getTabs();
      const btn  = btns[saved];
      if (btn && btn.getAttribute('aria-selected') !== 'true') {
        btn.click();
      }
      if (++attempts >= 15) clearInterval(retry);
    }, 100);
  }

  function attachListeners() {
    const btns = getTabs();
    if (!btns.length) return false;
    btns.forEach((btn, i) => {
      // Guard with a data attribute so reruns never add duplicate listeners.
      if (!btn.dataset.faastf1Bound) {
        btn.dataset.faastf1Bound = '1';
        btn.addEventListener('click', () => sessionStorage.setItem(TAB_KEY, String(i)));
      }
    });
    return true;
  }

  // Keep the observer running permanently — never disconnect it.
  // Every Streamlit rerun mutates the DOM; debounce and start the retry loop.
  let restoreTimer = null;
  const obs = new MutationObserver(() => {
    if (attachListeners()) {
      clearTimeout(restoreTimer);
      restoreTimer = setTimeout(restoreTab, 150);
    }
  });
  obs.observe(document.body, { childList: true, subtree: true });

  // Also run on initial page load.
  attachListeners();
  setTimeout(restoreTab, 150);

  document.addEventListener('keydown', function(e) {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    if (e.key >= '1' && e.key <= '9' && !e.ctrlKey && !e.metaKey && !e.altKey) {
      switchTab(parseInt(e.key) - 1);
    } else if (e.key === '0' && !e.ctrlKey && !e.metaKey && !e.altKey) {
      switchTab(9);
    }
  });
})();
</script>
"""


def _title_bar(state: dict, data: SessionData) -> None:
    import html as _html
    raw_driver = state.get("driver", "")
    driver = _html.escape(str(raw_driver))
    gp_text = _html.escape(str(state.get("gp", "")).upper())
    season_text = _html.escape(str(state.get("season", "")))
    model_text = _html.escape(str(state.get("model", "")))
    conf_text = f"{float(state.get('confidence', 0.0)):.0%}"

    # Compute current lap for the ruler: latest lap of the selected driver.
    feat_df = data.label_df if data.label_df is not None else data.feat_df
    current_lap = 0
    if feat_df is not None and not feat_df.empty and "LapNumber" in feat_df.columns:
        drv_df = (
            feat_df[feat_df["Driver"] == raw_driver]
            if raw_driver != "All" and "Driver" in feat_df.columns
            else feat_df
        )
        if not drv_df.empty:
            current_lap = int(drv_df["LapNumber"].max())

    ruler = lap_ruler_html(data.total_laps, data.sc_laps, data.vsc_laps, current_lap)

    sc_legend = ""
    if data.sc_laps or data.vsc_laps:
        parts = []
        if data.sc_laps:
            parts.append(f'<span style="color:{COLORS["accent"]};">■</span> SC')
        if data.vsc_laps:
            parts.append(f'<span style="color:{COLORS["medium"]};">■</span> VSC')
        sc_legend = (
            f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:10px;'
            f'color:{COLORS["text_3"]};letter-spacing:0.06em;">'
            + " · ".join(parts) + "</span>"
        )

    st.markdown(f"""
    <div style="padding:6px 0 10px;border-bottom:1px solid {COLORS['line']};margin-bottom:10px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:2px;">
        <div>
          <div style="font-weight:700;font-size:15px;letter-spacing:0.02em;">
            {gp_text} ·
            <span style="color:{COLORS['accent']}">{season_text}</span>
          </div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:11px;
                      color:{COLORS['text_2']};letter-spacing:0.04em;margin-top:2px;">
            RACE · {driver} · Model: {model_text} · Conf {conf_text}
          </div>
        </div>
        <div style="text-align:right;">
          <div style="font-family:'JetBrains Mono',monospace;font-size:11px;
                      color:{COLORS['text_3']};margin-bottom:4px;">
            {len(data.drivers)} DRIVERS · {data.total_laps} LAPS
          </div>
          {sc_legend}
        </div>
      </div>
      {ruler}
    </div>
    """, unsafe_allow_html=True)


def _empty_state() -> None:
    from src.app.dashboard.sidebar import RECENT_RACES
    st.markdown(f"""
    <div style="padding:48px 40px 18px;text-align:center;color:{COLORS['text_2']};">
      <div style="font-size:44px;margin-bottom:14px;">🏎</div>
      <div style="font-size:18px;font-weight:700;color:{COLORS['text']};
                  letter-spacing:0.06em;margin-bottom:8px;">
        FAASTF1 · STRATEGY TERMINAL
      </div>
      <div style="font-size:12px;letter-spacing:0.08em;margin-bottom:6px;">
        Pick a recent race below, or use the season &amp; Grand Prix selectors in the sidebar
      </div>
      <div style="font-size:10px;letter-spacing:0.14em;text-transform:uppercase;
                  color:{COLORS['text_3']};margin-top:18px;">
        Recent races · click to load
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Render recent races as real buttons (one-click load) centred in a 4-wide grid.
    n_cols = 4
    for row_start in range(0, len(RECENT_RACES), n_cols):
        chunk = RECENT_RACES[row_start:row_start + n_cols]
        cols = st.columns(n_cols)
        for col, (yr, gp) in zip(cols, chunk):
            with col:
                short = gp.replace(" Grand Prix", " GP")
                if st.button(f"{yr}  ·  {short}", key=f"recent_{yr}_{gp}",
                             use_container_width=True):
                    # Pre-seed the sidebar selector widgets, then rerun so the
                    # normal auto-load path picks up the new season/GP.
                    st.session_state["season_select"] = yr
                    st.session_state["gp_select"] = gp
                    st.session_state["gp_select_value"] = gp
                    st.rerun()


def _auto_load_changed(state: dict) -> bool:
    """Returns True when season/GP changed OR on first render (auto-load default race)."""
    prev = st.session_state.get("_prev_session_key")
    curr = f"{state['season']}|{state['gp']}"
    changed = prev != curr   # True on first render (None != curr) and on any change
    st.session_state["_prev_session_key"] = curr
    return changed


def _load_with_spinners(season: int, gp: str) -> SessionData:
    """Load race data, using Parquet-cached derived DataFrames when available.

    For races that have been pre-cached with scripts/precache_races.py, the full
    pipeline (Kalman, features, degradation, labels) is skipped — the results are
    loaded from disk in ~0.5s instead of recomputed in ~1s.
    """
    from scripts.precache_races import load_race_fast, load_race_derived
    from src.models.degradation_kalman import fit_kalman_per_stint
    from src.data.processor import build_feature_matrix
    from src.models.degradation import fit_degradation_rates
    from src.data.labeler import add_strategic_labels
    from src.app.dashboard.session import (
        _sc_lap_numbers,
        _sc_lap_numbers_from_track_status,
    )
    from src.data.fetcher import load_session

    placeholder = st.empty()
    load_source = "live"

    with placeholder.container():
        with st.spinner(f"Fetching lap data — {season} {gp}…"):
            session = None
            try:
                laps = load_race_fast(season, gp)
                load_source = "precache"
                if "LapTimeSeconds" not in laps.columns:
                    for col in laps.columns:
                        if "LapTime" in col and col.endswith("Seconds"):
                            laps["LapTimeSeconds"] = laps[col]
                            break
            except (FileNotFoundError, KeyError):
                from src.data.fetcher import get_laps, enrich_laps
                session = load_session(season, gp)
                laps = get_laps(session)
                laps["Year"] = season
                laps["EventName"] = gp
                laps = enrich_laps(laps, session, gp)
                load_source = "live"
    st.session_state["last_load_source"] = load_source

    # Try to load pre-computed derived DataFrames from Parquet cache.
    cached = load_race_derived(season, gp)

    with placeholder.container():
        kf_cached = cached.get("kf")
        feat_cached = cached.get("feat")
        deg_cached = cached.get("deg")
        if kf_cached is None or feat_cached is None:
            with st.spinner("Running Kalman filter + feature engineering…"):
                kf_df = kf_cached if kf_cached is not None else fit_kalman_per_stint(laps)
                feat_df = feat_cached if feat_cached is not None else build_feature_matrix(laps, use_kalman=True)
                deg_df = deg_cached if deg_cached is not None else fit_degradation_rates(laps)
        else:
            kf_df = kf_cached
            feat_df = feat_cached
            deg_df = deg_cached if deg_cached is not None else fit_degradation_rates(laps)

    with placeholder.container():
        if cached.get("label") is None:
            with st.spinner("Building strategic labels…"):
                compound_median_deg = (
                    deg_df.groupby("Compound")["DegRate"].median().to_dict()
                    if not deg_df.empty else None
                )
                label_df = add_strategic_labels(feat_df, compound_median_deg)
        else:
            label_df = cached["label"]

        drivers    = sorted(laps["Driver"].dropna().unique().tolist())
        total_laps = int(laps["LapNumber"].max()) if not laps.empty else 0
        sc_laps: list[int] = []
        vsc_laps: list[int] = []

        has_track_status = (
            "TrackStatus" in laps.columns
            and laps["TrackStatus"].notna().any()
        )
        # Cached filtered laps can miss entire SC lap numbers; only trust local
        # TrackStatus when we still have one row for every race lap.
        local_trackstatus_complete = (
            has_track_status
            and ("LapNumber" in laps.columns)
            and (laps["LapNumber"].dropna().nunique() >= total_laps)
        )

        if local_trackstatus_complete:
            sc_laps, vsc_laps = _sc_lap_numbers_from_track_status(
                laps[["LapNumber", "TrackStatus"]]
            )

        if not sc_laps and not vsc_laps:
            if session is None:
                with st.spinner("Loading session status timeline…"):
                    session = load_session(season, gp)
            try:
                sc_laps, vsc_laps = _sc_lap_numbers_from_track_status(
                    session.laps[["LapNumber", "TrackStatus"]].copy()
                )
            except (AttributeError, KeyError):
                sc_laps = _sc_lap_numbers(laps, "SafetyCar")
                vsc_laps = _sc_lap_numbers(laps, "VSC")

    placeholder.empty()

    # ── Weekend context: qualifying + sprint (auto-loaded, non-blocking) ────
    from src.data.qualifying import (
        load_quali_df, load_sprint_laps,
        extract_quali_df, extract_sprint_laps,
        is_sprint_weekend, compute_sprint_calibration,
    )
    quali_df: pd.DataFrame | None = None
    sprint_laps_df: pd.DataFrame | None = None
    sprint_flag = False

    with placeholder.container():
        with st.spinner("Loading qualifying data…"):
            try:
                quali_df = load_quali_df(season, gp)
                if quali_df is None or quali_df.empty:
                    quali_df = extract_quali_df(season, gp)
                quali_df = quali_df if (quali_df is not None and not quali_df.empty) else None
            except Exception:
                quali_df = None

        sprint_flag = is_sprint_weekend(season, gp)
        if sprint_flag:
            with st.spinner("Loading sprint race data…"):
                try:
                    sprint_laps_df = load_sprint_laps(season, gp)
                    if sprint_laps_df is None or sprint_laps_df.empty:
                        sprint_laps_df = extract_sprint_laps(season, gp)
                    sprint_laps_df = sprint_laps_df if (sprint_laps_df is not None and not sprint_laps_df.empty) else None
                except Exception:
                    sprint_laps_df = None

    placeholder.empty()

    return SessionData(
        laps=laps, kf_df=kf_df, feat_df=feat_df, deg_df=deg_df,
        label_df=label_df, drivers=drivers, total_laps=total_laps,
        sc_active=len(sc_laps) > 0, vsc_active=len(vsc_laps) > 0,
        sc_laps=sc_laps, vsc_laps=vsc_laps,
        quali_df=quali_df if (quali_df is not None and not quali_df.empty) else None,
        sprint_laps=sprint_laps_df,
        is_sprint_weekend=sprint_flag,
    )


def _clear_caches() -> None:
    """Drop all cached figures, values, and SHAP arrays on race change.

    Covers three namespaces:
      fig:*   — cached_figure() and cached_value() entries
      shap_*  — SHAP value arrays cached in shap_explain.py
    """
    to_drop = [
        k for k in st.session_state.keys()
        if isinstance(k, str) and (k.startswith("fig:") or k.startswith("shap_"))
    ]
    for k in to_drop:
        st.session_state.pop(k, None)


def main() -> None:
    st.set_page_config(
        page_title="FaastF1 · Strategy Terminal",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    # Inject CSS on every rerun (mtime-cached in theme.get_custom_css, so the
    # string is computed at most once per styles.css modification).
    st.markdown(get_custom_css(), unsafe_allow_html=True)
    if not st.session_state.get("_js_injected"):
        st.markdown(_KEYBOARD_SHORTCUTS_JS, unsafe_allow_html=True)
        st.session_state["_js_injected"] = True

    xgb_binary = load_xgb_binary()
    xgb_multi  = load_xgb_multi()

    for key in ("data", "drivers", "last_load_source"):
        if key not in st.session_state:
            st.session_state[key] = None

    state = render_sidebar(xgb_binary, xgb_multi)

    # ── Load trigger — fires on first render and whenever season/GP changes ──
    should_load = _auto_load_changed(state)

    if should_load:
        try:
            data = _load_with_spinners(state["season"], state["gp"])
            st.session_state.data    = data
            st.session_state.drivers = data.drivers
            _clear_caches()
            # Clear tab-level widget state so driver selectors reset to new race defaults.
            for key in ("h2h_d1", "h2h_d2", "pos_tracker_drivers", "driver_value"):
                st.session_state.pop(key, None)
        except Exception as e:
            err = str(e)
            if "DataNotLoadedError" in type(e).__name__ or "not been loaded" in err:
                st.warning(
                    f"**{state['season']} {state['gp']}** has no data available yet. "
                    "This race may not have happened yet or FastF1 hasn't indexed it. "
                    "Try a past race."
                )
            else:
                # Log the full exception server-side; show the user a generic
                # message so internal paths / library internals aren't disclosed.
                import logging as _logging
                _logging.getLogger(__name__).exception(
                    "Session load failed for %s %s", state["season"], state["gp"]
                )
                st.error(
                    "Failed to load this session. Please try another race; "
                    "if the problem persists, check the server logs."
                )
            st.session_state["_prev_session_key"] = None  # allow retry on next change
            st.stop()

    if st.session_state.data is None:
        _empty_state()
        st.stop()

    data: SessionData = st.session_state.data

    # ── Title strip ──────────────────────────────────────────────────────────
    _title_bar(state, data)

    # ── Race status banner ───────────────────────────────────────────────────
    if data.sc_active:
        race_banner("SC", "Safety Car deployed during this race",
                    right=f"laps {', '.join(str(l) for l in data.sc_laps[:6])}"
                          + (" …" if len(data.sc_laps) > 6 else ""))
    elif data.vsc_active:
        race_banner("VSC", "Virtual Safety Car deployed during this race",
                    right=f"laps {', '.join(str(l) for l in data.vsc_laps[:6])}"
                          + (" …" if len(data.vsc_laps) > 6 else ""))

    # ── Build filtered feature view ──────────────────────────────────────────
    label_df = data.label_df
    feat_df  = label_df if label_df is not None else data.feat_df
    driver   = state["driver"]

    # Tabs treat feat_view as read-only; skip the .copy() to avoid duplicating
    # the full feature frame on every rerun. Tabs that mutate (rare) make their
    # own local copy.
    feat_view = (
        feat_df[feat_df["Driver"] == driver]
        if driver != "All"
        else feat_df
    )

    # ── Tabs (keyboard shortcuts 1–8) ────────────────────────────────────────
    # Tabs follow a pre-race → live → post-race workflow:
    #   Overview (landing) · Weekend (pre-race) · Strategy/Tyre/Pit/Compound
    #   (live analysis) · Positions/H2H (race review) · Why (model) · Season (championship)
    st.markdown(
        '<div style="font-family:JetBrains Mono,monospace;font-size:10px;'
        f'color:{COLORS["text_3"]};letter-spacing:0.14em;'
        'text-transform:uppercase;margin:-2px 0 4px;">'
        '1 Overview · 2 Weekend · 3 Strategy · 4 Tyre · 5 Pit · 6 Compound · 7 Pos · 8 H2H · 9 Why · 0 Season'
        '</div>',
        unsafe_allow_html=True,
    )
    tab_list = st.tabs([
        "🏠  OVERVIEW",
        "🗓️  WEEKEND",
        "🗺️  STRATEGY",
        "📉  TYRE DEG",
        "🎯  PIT PROB",
        "🧪  COMPOUND",
        "📍  POSITIONS",
        "⚡  HEAD-TO-HEAD",
        "🔍  WHY",
        "🏆  SEASON",
    ])
    with tab_list[0]:
        tabs.render_overview(state, data, feat_view)
    with tab_list[1]:
        tabs.render_qualifying(state, data, feat_view)
    with tab_list[2]:
        tabs.render_strategy_timeline(state, data, feat_view)
    with tab_list[3]:
        tabs.render_degradation(state, data, feat_view)
    with tab_list[4]:
        tabs.render_pit_probability(state, data, feat_view)
    with tab_list[5]:
        tabs.render_compound_rec(state, data, feat_view)
    with tab_list[6]:
        tabs.render_position_tracker(state, data, feat_view)
    with tab_list[7]:
        tabs.render_head_to_head(state, data, feat_view)
    with tab_list[8]:
        tabs.render_shap_explain(state, data, feat_view)
    with tab_list[9]:
        tabs.render_season_standings(state, data, feat_view)


if __name__ == "__main__":
    main()
