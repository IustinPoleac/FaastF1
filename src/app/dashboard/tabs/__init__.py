"""Dashboard tabs.

Each `render_*` is wrapped with `st.fragment` when available (Streamlit ≥1.33)
so that interactions inside a tab (e.g. a slider, multiselect) only rerun that
tab's body instead of the entire app. On older Streamlit versions the import
falls back to the raw render function — behaviour is unchanged, just slower.
"""

from __future__ import annotations

import streamlit as st

from .overview import render as _render_overview
from .degradation import render as _render_degradation
from .pit_probability import render as _render_pit_probability
from .strategy_timeline import render as _render_strategy_timeline
from .compound_rec import render as _render_compound_rec
from .shap_explain import render as _render_shap_explain
from .head_to_head import render as _render_head_to_head
from .position_tracker import render as _render_position_tracker
from .season_standings import render as _render_season_standings
from .qualifying import render as _render_qualifying
from .ai_strategist import render as _render_ai_strategist


def _maybe_fragment(fn):
    """Wrap with `st.fragment` on Streamlit versions that support it."""
    frag = getattr(st, "fragment", None)
    if frag is None:
        return fn
    return frag(fn)


render_overview = _maybe_fragment(_render_overview)
render_degradation = _maybe_fragment(_render_degradation)
render_pit_probability = _maybe_fragment(_render_pit_probability)
render_strategy_timeline = _maybe_fragment(_render_strategy_timeline)
render_compound_rec = _maybe_fragment(_render_compound_rec)
render_shap_explain = _maybe_fragment(_render_shap_explain)
render_head_to_head = _maybe_fragment(_render_head_to_head)
render_position_tracker = _maybe_fragment(_render_position_tracker)
render_season_standings = _maybe_fragment(_render_season_standings)
render_qualifying = _maybe_fragment(_render_qualifying)
render_ai_strategist = _maybe_fragment(_render_ai_strategist)


__all__ = [
    "render_overview",
    "render_degradation",
    "render_pit_probability",
    "render_strategy_timeline",
    "render_compound_rec",
    "render_shap_explain",
    "render_head_to_head",
    "render_position_tracker",
    "render_season_standings",
    "render_qualifying",
    "render_ai_strategist",
]
