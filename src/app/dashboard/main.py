"""
FaastF1 · Strategy Terminal 3.0
Run: streamlit run src/app/dashboard/main.py
"""

import logging
import os
import sys

# Ensure project root is on sys.path so absolute imports work when this file
# is run directly via `streamlit run src/app/dashboard/main.py`.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

try:  # optional: read ANTHROPIC_API_KEY and friends from a local .env file
    from dotenv import load_dotenv
    load_dotenv(os.path.join(_ROOT, ".env"))
except ImportError:
    pass

from src.app.dashboard.models import load_xgb_binary, load_xgb_multi
from src.app.dashboard.session import SessionData
from src.app.dashboard.sidebar import render_sidebar
from src.app.dashboard.theme import get_custom_css, COLORS
from src.app.dashboard.components import race_banner, lap_ruler_html
import src.app.dashboard.tabs as tabs


_KEYBOARD_SHORTCUTS_JS = """
<script>
(function() {
  if (window.__faastf1Keys) return;
  window.__faastf1Keys = true;
  const TAB_KEY = 'faastf1_active_tab';

  function getTabs() {
    return document.querySelectorAll('button[role="tab"]');
  }

  let retry = null;

  function switchTab(n) {
    clearInterval(retry);   // a pending restore must never undo a fresh choice
    const btns = getTabs();
    if (btns[n]) {
      sessionStorage.setItem(TAB_KEY, String(n));
      btns[n].click();
    }
  }

  // Changing race rebuilds the tab bar on the first tab: go back to the one in
  // use. React can override a single programmatic click, so try a few times.
  function restoreTab() {
    clearInterval(retry);
    const saved = parseInt(sessionStorage.getItem(TAB_KEY) || '0');
    let attempts = 0;
    retry = setInterval(() => {
      const btn = getTabs()[saved];
      if (btn && btn.getAttribute('aria-selected') !== 'true') btn.click();
      if (++attempts >= 10) clearInterval(retry);
    }, 100);
  }

  document.addEventListener('click', (e) => {
    if (!e.isTrusted) return;
    const i = [...getTabs()].indexOf(e.target.closest('button[role="tab"]'));
    if (i >= 0) { clearInterval(retry); sessionStorage.setItem(TAB_KEY, String(i)); }
  }, true);

  // Only a brand-new tab bar needs restoring, not every change on the page.
  let known = null;
  new MutationObserver(() => {
    const first = getTabs()[0] || null;
    if (first && first !== known) { known = first; restoreTab(); }
  }).observe(document.body, { childList: true, subtree: true });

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


def _strip_html(verdict: str, color: str, detail: str) -> str:
    return (
        f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:11px;'
        f'letter-spacing:0.04em;margin:4px 0 6px;">'
        f'<span style="color:{color};font-weight:700;">{verdict}</span>'
        f'<span style="color:{COLORS["text_2"]};"> · {detail}</span></div>'
    )


def _decision_readout_html(state: dict, data: SessionData, xgb_binary, xgb_multi) -> str:
    """One-line decision strip for the title bar: the most decision-critical
    numbers (pit chance now, pit window, recommended compound) visible from
    every tab — not just inside the Pit Predictor tab.

    Returns "" when it can't be computed (no driver selected, no model, any
    prediction error) so the title bar renders unchanged in those cases.
    """
    driver = str(state.get("driver", ""))
    if driver in ("", "All") or xgb_binary is None:
        return ""
    lap = int(state.get("lap") or data.total_laps)
    if lap >= data.total_laps:
        return _strip_html("REPLAY", COLORS["text_2"], "move Race lap in the sidebar to see the call at any point")
    feat_df = data.label_df if data.label_df is not None else data.feat_df
    if feat_df is None or feat_df.empty or "Driver" not in feat_df.columns:
        return ""
    drv = feat_df[(feat_df["Driver"] == driver) & (feat_df["LapNumber"] <= lap)]
    if drv.empty or "LapNumber" not in drv.columns:
        return ""
    drv = drv.sort_values("LapNumber")

    from src.app.dashboard.components import cached_value

    def _compute() -> str:
        import numpy as np
        from src.config import PIT_BOX_THRESHOLD, PIT_DECISION_THRESHOLD, PIT_WINDOW
        from src.data.processor import prepare_X_y, prepare_X_y_multiclass
        from src.app.dashboard.inference import predict_pitstop
        from src.app.dashboard.theme import COMPOUND_NAMES

        alpha = 1 - float(state.get("confidence", 0.9))
        X, _, cols = prepare_X_y(drv)
        r = predict_pitstop(xgb_binary, X, cols, alpha=alpha, mode="binary")
        probs = np.asarray(r["probs"])[:, 1]
        p_now = float(probs[-1])

        fit_txt = ""
        # In the rain the tyre choice is worse than a guess, so it is not shown.
        if xgb_multi is not None and not drv["WetRace"].any():
            Xm, _, colsm = prepare_X_y_multiclass(drv)
            rm = predict_pitstop(xgb_multi, Xm, colsm, alpha=alpha, mode="multiclass")
            best = int(np.asarray(rm["probs"])[-1, 1:].argmax()) + 1
            fit_txt = COMPOUND_NAMES.get(best, "")

        if p_now >= PIT_BOX_THRESHOLD:
            verdict, v_color = "BOX", COLORS["accent"]
        elif p_now >= PIT_DECISION_THRESHOLD:
            verdict, v_color = "STOP LIKELY", COLORS["medium"]
        else:
            verdict, v_color = "STAY OUT", COLORS["text_2"]
        detail = f"lap {int(drv['LapNumber'].iloc[-1])} · {p_now:.0%} chance of a stop in the next {PIT_WINDOW} laps"
        if fit_txt and verdict != "STAY OUT":
            detail += f" · likely tyre {fit_txt}"
        return _strip_html(verdict, v_color, detail)

    try:
        key = (
            f"decision_strip_{state.get('season')}_{state.get('gp')}"
            f"_{driver}_{lap}_{state.get('confidence')}"
        )
        return cached_value(key, _compute)
    except Exception:
        logging.getLogger(__name__).exception("Decision strip failed for %s", driver)
        return ""


def _title_bar(state: dict, data: SessionData,
               xgb_binary=None, xgb_multi=None) -> None:
    import html as _html
    raw_driver = state.get("driver", "")
    driver = _html.escape(str(raw_driver))
    driver_label = "All drivers" if raw_driver == "All" else driver
    gp_text = _html.escape(str(state.get("gp", "")).upper())
    season_text = _html.escape(str(state.get("season", "")))
    # Plain-English model names for the meta line; raw keys stay internal.
    model_text = _html.escape({
        "XGB · Binary":   "Pit-prediction model",
        "XGB · Compound": "Tyre-choice model",
        "BiLSTM":         "Trend model",
    }.get(str(state.get("model", "")), str(state.get("model", ""))))
    conf_text = f"{float(state.get('confidence', 0.0)):.0%}"

    current_lap = int(state.get("lap") or data.total_laps)
    ruler = lap_ruler_html(data.total_laps, data.sc_laps, data.vsc_laps, current_lap)
    decision_html = _decision_readout_html(state, data, xgb_binary, xgb_multi)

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

    title_html = f"""
    <div style="padding:6px 0 10px;border-bottom:1px solid {COLORS['line']};margin-bottom:10px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:2px;">
        <div>
          <div style="font-weight:700;font-size:15px;letter-spacing:0.02em;">
            {gp_text} ·
            <span style="color:{COLORS['accent']}">{season_text}</span>
          </div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:11px;
                      color:{COLORS['text_2']};letter-spacing:0.04em;margin-top:2px;">
            RACE · {driver_label} · {model_text} · {conf_text} confidence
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
      {decision_html}
      {ruler}
    </div>
    """
    # An empty legend leaves a blank line, which ends the HTML block in Markdown
    # and printed a stray "</div>" on the page.
    st.markdown("\n".join(line for line in title_html.splitlines() if line.strip()), unsafe_allow_html=True)


def _open_race(season: int, gp: str, driver: str | None = None, lap: int | None = None) -> None:
    """Button callback. Selector values may only be changed before they are drawn."""
    st.session_state["season_select"] = season
    st.session_state["gp_select"] = gp
    st.session_state["gp_select_value"] = gp
    st.session_state["_load_now"] = True
    if driver:
        st.session_state["_demo_driver"] = driver
        st.session_state["_demo_lap"] = lap


def _empty_state() -> None:
    from src.app.dashboard.sidebar import RECENT_RACES
    chip_style = (
        f"display:inline-block;padding:5px 12px;margin:0 4px;"
        f"border:1px solid {COLORS['line']};background:{COLORS['surface']};"
        f"font-family:'JetBrains Mono',monospace;font-size:10px;"
        f"letter-spacing:0.12em;color:{COLORS['text_2']};"
    )
    st.markdown(f"""
    <div style="padding:40px 40px 0;text-align:center;">
      <div style="width:44px;height:34px;margin:0 auto 14px;background:{COLORS['accent']};
                  transform:skewX(-12deg);display:flex;align-items:center;
                  justify-content:center;">
        <span style="transform:skewX(12deg);font-weight:900;font-size:20px;
                     color:#fff;font-family:'Titillium Web',sans-serif;">F</span>
      </div>
      <div style="font-size:20px;font-weight:700;color:{COLORS['text']};
                  letter-spacing:0.04em;margin-bottom:10px;">
        FaastF1 · Strategy Terminal
      </div>
      <div style="font-size:13px;color:{COLORS['text_2']};max-width:540px;
                  margin:0 auto 6px;line-height:1.7;">
        An AI-powered race strategy tool for Formula 1. Load any race below and the
        app will show you <strong style="color:{COLORS['text']}">when drivers are likely
        to pit</strong>, which <strong style="color:{COLORS['text']}">tyre to switch to</strong>,
        and <strong style="color:{COLORS['text']}">why the model thinks what it thinks</strong>.
      </div>
      <div style="font-size:12px;color:{COLORS['text_3']};max-width:500px;
                  margin:0 auto 16px;line-height:1.6;">
        New to F1? Every chart and number has a plain-English explanation — look for
        the <strong style="color:{COLORS['text_2']}">Glossary</strong> at the top of each tab.
      </div>
      <div style="margin:0 auto 26px;">
        <span style="{chip_style}" title="Prediction sets are calibrated on races the model never saw, separately for laps before a stop and laps without one, so 90% means 90% of real stops too.">CONFORMAL PREDICTION SETS</span>
        <span style="{chip_style}" title="Every pit call is explained: SHAP values show which signals pushed the model toward PIT or STAY.">SHAP EXPLAINABILITY</span>
        <span style="{chip_style}" title="A Kalman filter tracks each tyre's latent degradation state lap by lap, smoothing out traffic and driver noise.">KALMAN TYRE STATE</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # How it works — three steps
    col1, col2, col3 = st.columns(3)
    step_style = (
        f"background:{COLORS['surface']};border:1px solid {COLORS['line']};"
        "border-radius:8px;padding:16px;text-align:center;"
    )
    num_style = (
        f"font-family:'JetBrains Mono',monospace;font-size:18px;font-weight:600;"
        f"color:{COLORS['accent']};margin-bottom:8px;"
    )
    with col1:
        st.markdown(
            f'<div style="{step_style}">'
            f'<div style="{num_style}">01</div>'
            f'<div style="font-size:12px;font-weight:700;color:{COLORS["text"]};margin-bottom:4px;">Pick a race</div>'
            f'<div style="font-size:11px;color:{COLORS["text_2"]};line-height:1.5;">'
            f'Use the sidebar or click any race below. Data loads in a few seconds.</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div style="{step_style}">'
            f'<div style="{num_style}">02</div>'
            f'<div style="font-size:12px;font-weight:700;color:{COLORS["text"]};margin-bottom:4px;">Select a driver</div>'
            f'<div style="font-size:11px;color:{COLORS["text_2"]};line-height:1.5;">'
            f'The sidebar lets you focus on one driver or view the whole field at once.</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div style="{step_style}">'
            f'<div style="{num_style}">03</div>'
            f'<div style="font-size:12px;font-weight:700;color:{COLORS["text"]};margin-bottom:4px;">Explore the tabs</div>'
            f'<div style="font-size:11px;color:{COLORS["text_2"]};line-height:1.5;">'
            f'Start with the Pit Predictor tab. Try the AI Strategist to ask questions in plain English.</div></div>',
            unsafe_allow_html=True,
        )

    # One-click demo: lands on a pre-cached race with a driver pre-selected so
    # the decision strip in the title bar lights up immediately.
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    _c1, _c2, _c3 = st.columns([1, 2, 1])
    with _c2:
        st.button("▶  Try a demo — 2024 Las Vegas GP · VER", key="demo_btn",
                  use_container_width=True, type="primary",
                  on_click=_open_race, args=(2024, "Las Vegas Grand Prix", "VER", 9))

    st.markdown(
        f'<div style="font-size:11px;letter-spacing:0.12em;text-transform:uppercase;'
        f'color:{COLORS["text_3"]};text-align:center;margin:28px 0 10px;">'
        f'Recent races — click to load</div>',
        unsafe_allow_html=True,
    )

    # Render recent races as real buttons (one-click load) centred in a 4-wide grid.
    n_cols = 4
    for row_start in range(0, len(RECENT_RACES), n_cols):
        chunk = RECENT_RACES[row_start:row_start + n_cols]
        cols = st.columns(n_cols)
        for col, (yr, gp) in zip(cols, chunk):
            with col:
                short = gp.replace(" Grand Prix", " GP")
                st.button(f"{yr}  ·  {short}", key=f"recent_{yr}_{gp}",
                          use_container_width=True, on_click=_open_race, args=(yr, gp))


def _auto_load_changed(state: dict) -> bool:
    """True when the user picked another season or race.

    The first render only remembers the default selection, so visitors see the
    welcome page instead of whichever race happens to be first in the list.
    """
    prev = st.session_state.get("_prev_session_key")
    curr = f"{state['season']}|{state['gp']}"
    changed = st.session_state.pop("_load_now", False) or (prev is not None and prev != curr)
    st.session_state["_prev_session_key"] = curr
    return changed


def _load_with_spinners(season: int, gp: str) -> SessionData:
    """Load one race; the first visit downloads it, later ones read the cache."""
    from src.data.races import load_race

    placeholder = st.empty()
    with placeholder.container():
        with st.spinner(f"Loading {season} {gp}…"):
            race = load_race(season, gp)
    st.session_state["last_load_source"] = race.source

    laps = race.pace_laps
    everyone = race.all_laps
    flags = everyone.groupby("LapNumber")[["SafetyCar", "VSC"]].max()
    sc_laps = flags.index[flags["SafetyCar"] == 1].astype(int).tolist()
    vsc_laps = flags.index[flags["VSC"] == 1].astype(int).tolist()
    drivers = sorted(everyone["Driver"].dropna().unique().tolist())
    total_laps = int(everyone["TotalLaps"].iloc[0])

    placeholder.empty()

    # ── Weekend context: qualifying + sprint (auto-loaded, non-blocking) ────
    from src.data.qualifying import (
        load_quali_df, load_sprint_laps,
        extract_quali_df, extract_sprint_laps,
        is_sprint_weekend,
    )
    quali_df = None
    sprint_laps_df = None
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
        laps=laps, kf_df=race.kf, feat_df=race.features, deg_df=race.degradation,
        label_df=race.features, all_laps=everyone, results=race.results, drivers=drivers, total_laps=total_laps,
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
    # st.markdown strips <script>, so the shortcuts never ran before.
    st.html(_KEYBOARD_SHORTCUTS_JS, unsafe_allow_javascript=True)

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
            for key in ("h2h_d1", "h2h_d2", "pos_tracker_drivers", "driver_value", "race_lap",
                        "agent_retriever", "agent_history"):
                st.session_state.pop(key, None)
            # Demo flow: pre-select the showcase driver, then rerun once so the
            # sidebar (already rendered this run) picks up the new default.
            demo_drv = st.session_state.pop("_demo_driver", None)
            st.session_state["race_lap"] = st.session_state.pop("_demo_lap", data.total_laps)
            if demo_drv and demo_drv in (data.drivers or []):
                st.session_state["driver_value"] = demo_drv
            st.session_state.pop("driver_select", None)
            st.session_state["_prev_session_key"] = f"{state['season']}|{state['gp']}"
            st.rerun()  # the sidebar was drawn before this race was loaded
        except (st.runtime.scriptrunner.RerunException, st.runtime.scriptrunner.StopException):
            raise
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
                logging.getLogger(__name__).exception(
                    "Session load failed for %s %s", state["season"], state["gp"]
                )
                st.error(
                    "Failed to load this session. Please try another race; "
                    "if the problem persists, check the server logs."
                )
            st.session_state.data = None
            st.stop()

    if st.session_state.data is None:
        _empty_state()
        st.stop()

    data: SessionData = st.session_state.data

    # ── Title strip ──────────────────────────────────────────────────────────
    _title_bar(state, data, xgb_binary, xgb_multi)

    from src.config import TRAIN_YEARS
    if int(state["season"]) in TRAIN_YEARS:
        st.caption(
            f"The models were trained on {TRAIN_YEARS[0]}–{TRAIN_YEARS[-1]}, so calls for this race look "
            f"better than they would live. Seasons from {TRAIN_YEARS[-1] + 1} on were never seen in training."
        )
    if bool(data.all_laps["WetRace"].iloc[0]):
        st.caption("Wet race: stops are harder to predict in the rain, and the tyre recommendation does not apply.")
    if not bool(data.all_laps["TyreDataOk"].iloc[0]):
        st.caption("The official feed lost tyre data for this race, so the calls are not reliable.")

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
    # Every feature is causal, so cutting the frame at the chosen lap shows
    # exactly what the models would have said at that moment.
    feat_view = feat_df[feat_df["LapNumber"] <= int(state.get("lap") or data.total_laps)]
    if driver != "All":
        feat_view = feat_view[feat_view["Driver"] == driver]

    # ── Tabs (keyboard shortcuts 1–8) ────────────────────────────────────────
    # Tabs follow a pre-race → live → post-race workflow:
    #   Overview (landing) · Weekend (pre-race) · Strategy/Tyre/Pit/Compound
    #   (live analysis) · Positions/H2H (race review) · Why (model) · Season (championship)
    st.markdown(
        '<div style="font-family:JetBrains Mono,monospace;font-size:10px;'
        f'color:{COLORS["text_3"]};letter-spacing:0.14em;'
        'text-transform:uppercase;margin:-2px 0 4px;">'
        'Keys 1–9 jump to tab · 0 = Season'
        '</div>',
        unsafe_allow_html=True,
    )
    # Numbered mono labels double as the keyboard-shortcut legend; no emoji
    # in navigation chrome (renders inconsistently per OS, reads as template).
    tab_list = st.tabs([
        "01 OVERVIEW",
        "02 WEEKEND",
        "03 STRATEGY",
        "04 TYRE WEAR",
        "05 PIT PREDICTOR",
        "06 TYRE CHOICE",
        "07 POSITIONS",
        "08 HEAD-TO-HEAD",
        "09 WHY THE MODEL SAYS SO",
        "10 SEASON",
        "11 AI STRATEGIST",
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
    with tab_list[10]:
        tabs.render_ai_strategist(state, data, feat_view)


if __name__ == "__main__":
    main()
