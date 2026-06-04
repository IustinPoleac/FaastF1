"""Reusable HTML/Streamlit UI components."""

from __future__ import annotations
import html as _html
import logging as _logging
from typing import Callable

import plotly.graph_objects as go
import streamlit as st

from .theme import COLORS, COMPOUND_COLOR

_log = _logging.getLogger(__name__)


def _esc(value: object) -> str:
    """Escape arbitrary text for safe HTML interpolation."""
    return _html.escape(str(value)) if value is not None else ""


def safe_warn(label: str, exc: BaseException) -> None:
    """Surface a generic, non-disclosing warning to the user.

    Logs the full exception (with traceback) server-side so operators can
    debug, but never echoes the raw exception text to the browser — that text
    can leak file paths, column names, or other internals (CWE-209).
    """
    _log.exception("%s: %s", label, exc)
    st.warning(f"{label}. Try a different selection; details are in the server logs.")


def cached_figure(cache_key: str, builder: Callable[[], go.Figure]) -> go.Figure:
    """Return a cached Plotly figure, computing it only when the key changes.

    Keys are namespaced with a `fig:` prefix so `_clear_figure_cache()` in
    `main.py` can drop them all on race change without touching unrelated
    session_state entries. Call with a lambda so the builder is only evaluated
    on a cache miss.

    Example:
        fig = cached_figure(f"gantt_{season}_{gp}", lambda: build_strategy_gantt(data))
    """
    namespaced = cache_key if cache_key.startswith("fig:") else f"fig:{cache_key}"
    if namespaced not in st.session_state:
        st.session_state[namespaced] = builder()
    return st.session_state[namespaced]


def cached_value(cache_key: str, builder: Callable[[], object]):
    """Generic session-state cache for arbitrary heavy values (e.g. (fig, meta)).

    Same `fig:` namespace as cached_figure so race-change clears them together.
    """
    namespaced = cache_key if cache_key.startswith("fig:") else f"fig:{cache_key}"
    if namespaced not in st.session_state:
        st.session_state[namespaced] = builder()
    return st.session_state[namespaced]


def _kpi_card_html(
    label: str, value: str, unit: str = "",
    foot_left: str = "", foot_right: str = "",
    tone: str = "default", sub: str = "", delta: str = "",
    invert_delta: bool = False,
) -> str:
    """Return the raw HTML for a single KPI card (no st.markdown call)."""
    tone_class = {"default": "", "accent": "accent", "warn": "warn"}.get(tone, "")
    label = _esc(label)
    value = _esc(value)
    unit = _esc(unit)
    foot_left = _esc(foot_left)
    foot_right = _esc(foot_right)
    sub_html = f'<span class="sub">{_esc(sub)}</span>' if sub else ""
    card_class = f"kpi-card {tone_class}".strip()
    if delta:
        is_positive = delta.startswith("+")
        is_negative = delta.startswith("-")
        arrow = "▲" if is_positive else ("▼" if is_negative else "●")
        if is_positive:
            delta_cls = "kpi-delta--down" if invert_delta else "kpi-delta--up"
        elif is_negative:
            delta_cls = "kpi-delta--up" if invert_delta else "kpi-delta--down"
        else:
            delta_cls = "kpi-delta--neutral"
        delta_display = delta.lstrip("+-")
        delta_html = (
            f'<div class="kpi-delta-row">'
            f'<span class="kpi-delta {delta_cls}">{arrow} {delta_display}</span>'
            f'</div>'
        )
    else:
        delta_html = (
            '<div class="kpi-delta-row" aria-hidden="true">'
            '<span class="kpi-delta kpi-delta--ghost">● –</span></div>'
        )
    return (
        f'<div class="{card_class}">'
        f'<div class="kpi-label"><span>{label}</span><span class="unit">{unit}</span></div>'
        f'<div class="kpi-value {tone_class}">{value}{sub_html}</div>'
        f'{delta_html}'
        f'<div class="kpi-foot"><span>{foot_left}</span><span>{foot_right}</span></div>'
        f'</div>'
    )


def kpi_row(cards: list[dict]) -> None:
    """Render a row of KPI cards at guaranteed equal height.

    Uses CSS Grid with `auto-fit` + `minmax(180px, 1fr)` so cards wrap onto a
    second row on narrow viewports instead of becoming unreadably thin. On wide
    screens the layout is identical to the previous fixed `repeat(N, 1fr)`.
    Each dict accepts the same kwargs as kpi_card().
    """
    inner = "".join(_kpi_card_html(**c) for c in cards)
    st.markdown(
        '<div style="display:grid;'
        'grid-template-columns:repeat(auto-fit, minmax(180px, 1fr));'
        f'gap:12px;margin-bottom:4px;">{inner}</div>',
        unsafe_allow_html=True,
    )


def kpi_card(
    label: str, value: str, unit: str = "",
    foot_left: str = "", foot_right: str = "",
    tone: str = "default", sub: str = "", delta: str = "",
    invert_delta: bool = False,
) -> None:
    """Render a single KPI card via st.markdown.

    Prefer kpi_row() when rendering multiple cards in a row — it guarantees
    equal height by placing all cards in one HTML block.
    """
    st.markdown(_kpi_card_html(
        label=label, value=value, unit=unit,
        foot_left=foot_left, foot_right=foot_right,
        tone=tone, sub=sub, delta=delta, invert_delta=invert_delta,
    ), unsafe_allow_html=True)


def pit_gauge_html(probability: float, color: str | None = None) -> str:
    """SVG circular donut gauge."""
    if color is None:
        color = COLORS["accent"] if probability > 0.5 else COLORS["text_2"]
    pct = max(0.0, min(1.0, probability)) * 100
    circ = 2 * 3.14159265 * 42.5
    filled = (pct / 100) * circ
    return (
        f'<svg aria-hidden="true" fill="none" height="80" width="80" viewBox="0 0 100 100"'
        f' style="transform:rotate(-90deg);display:block;margin:0 auto;">'
        f'<circle cx="50" cy="50" r="42.5" stroke-width="12" stroke-linecap="round"'
        f' style="opacity:.18;stroke:{color};stroke-dasharray:{circ:.1f} {circ:.1f};" />'
        f'<circle cx="50" cy="50" r="42.5" stroke-width="12" stroke-linecap="round"'
        f' style="stroke:{color};transition:stroke-dasharray 300ms;'
        f'stroke-dasharray:{filled:.1f} {circ:.1f};" />'
        f'<text x="50" y="50" text-anchor="middle" dominant-baseline="central"'
        f' style="font-family:\'JetBrains Mono\',monospace;font-size:17px;font-weight:700;'
        f'fill:{color};transform:rotate(90deg);transform-origin:50% 50%;">{pct:.0f}%</text>'
        f'</svg>'
    )


def stat_row_html(stats: list[tuple[str, str]]) -> str:
    n = len(stats)
    cells = "".join(
        f'<div class="stat-row-cell">'
        f'<div class="stat-row-label">{_esc(lbl)}</div>'
        f'<div class="stat-row-value">{_esc(val)}</div>'
        f'</div>'
        for lbl, val in stats
    )
    return (
        f'<div class="stat-row" style="grid-template-columns:repeat({n},1fr);">'
        f'{cells}</div>'
    )


def compound_badge(compound: str, label: str | None = None) -> str:
    color = COMPOUND_COLOR.get(compound.upper(), COLORS["text_2"])
    text = _esc(label or compound.upper())
    return (
        f'<span class="cbadge">'
        f'<span style="width:10px;height:10px;border-radius:50%;background:{color};'
        f'box-shadow:0 0 6px {color}80;display:inline-block;flex-shrink:0;"></span>'
        f'{text}</span>'
    )


def cliff_badge(label: str = "Deg cliff") -> str:
    """Header pill for Kalman cliff threshold line (matches compound_badge layout)."""
    o = "#FFA500"
    return (
        f'<span class="cbadge">'
        f'<span style="width:10px;height:10px;border-radius:50%;background:{o};'
        f'box-shadow:0 0 6px rgba(255,165,0,0.45);display:inline-block;flex-shrink:0;"></span>'
        f'{label}</span>'
    )


def empty_state(
    icon: str = "◎",
    heading: str = "No data",
    hint: str = "",
    action: str = "",
) -> None:
    """Styled empty-state card matching the section-card aesthetic."""
    hint_html = f'<div style="font-size:12px;color:var(--c-text-3);margin-top:6px;">{_esc(hint)}</div>' if hint else ""
    action_html = (
        f'<div style="margin-top:14px;font-size:10px;letter-spacing:0.16em;'
        f'text-transform:uppercase;color:var(--c-accent);font-weight:700;">{_esc(action)}</div>'
    ) if action else ""
    st.markdown(
        f'<div style="background:var(--c-surface);border:1px solid var(--c-line);'
        f'border-left:3px solid var(--c-line);padding:40px 24px;text-align:center;'
        f'margin:14px 0;">'
        f'<div style="font-size:32px;margin-bottom:12px;">{icon}</div>'
        f'<div style="font-size:14px;font-weight:600;color:var(--c-text);">{_esc(heading)}</div>'
        f'{hint_html}{action_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_card_open(
    title: str, subtitle: str = "", right_html: str = "", warn: bool = False,
) -> None:
    cls = "section-card warn" if warn else "section-card"
    # title/subtitle are escaped (may contain data-derived strings); right_html is
    # intentionally raw — callers pass pre-built component HTML (e.g. badges).
    st.markdown(f"""
    <div class="{cls}">
      <div class="section-head">
        <div>
          <div class="section-title">{_esc(title)}</div>
          <div class="section-sub">{_esc(subtitle)}</div>
        </div>
        <div>{right_html}</div>
      </div>
    """, unsafe_allow_html=True)


def section_card_close() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def race_banner(kind: str, message: str, right: str = "") -> None:
    vsc_class = {"VSC": "vsc", "DEG": "cliff"}.get(kind, "")
    kind_e = _esc(kind)
    msg_e = _esc(message)
    right_e = _esc(right)
    st.markdown(f"""
    <div class="race-banner {vsc_class}">
      <span class="tag-sc">{kind_e}</span>
      <span>{msg_e}</span>
      <span style="flex:1"></span>
      <span style="font-family:'JetBrains Mono',monospace;color:{COLORS['medium']};">{right_e}</span>
    </div>
    """, unsafe_allow_html=True)


def lap_ruler_html(
    total_laps: int,
    sc_laps: list[int],
    vsc_laps: list[int],
    current_lap: int = 0,
) -> str:
    """Full-width lap progress ruler: completed vs remaining, SC/VSC overlaid.

    Uses a single SVG with one <rect> per lap plus a 'now' cursor line.
    SC laps (red) and VSC laps (yellow) override the completed/remaining color.
    """
    if total_laps <= 0:
        return ""
    sc_set = set(sc_laps)
    vsc_set = set(vsc_laps)
    cell_w, gap, height = 8, 1, 8
    width = total_laps * (cell_w + gap)
    rects = []
    for lap in range(1, total_laps + 1):
        x = (lap - 1) * (cell_w + gap)
        if lap in sc_set:
            color = "var(--c-accent, #E8002D)"
        elif lap in vsc_set:
            color = "var(--c-medium, #FFF200)"
        elif lap <= current_lap:
            color = "rgba(255,255,255,0.28)"
        else:
            color = "rgba(255,255,255,0.06)"
        rects.append(
            f'<rect x="{x}" y="0" width="{cell_w}" height="{height}" rx="1.5" '
            f'fill="{color}"><title>L{lap}</title></rect>'
        )
    cursor = ""
    if 0 < current_lap <= total_laps:
        cx = current_lap * (cell_w + gap) - gap // 2
        cursor = (
            f'<rect x="{cx}" y="-2" width="2" height="{height + 4}" rx="1" '
            f'fill="rgba(var(--c-accent-rgb,232,0,45),0.9)"/>'
        )
    progress_pct = f"{current_lap}/{total_laps}" if current_lap > 0 else f"{total_laps} laps"
    return (
        f'<div style="margin:8px 0 6px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;'
        f'margin-bottom:3px;">'
        f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:10px;'
        f'color:rgba(255,255,255,0.35);letter-spacing:0.08em;">L1</span>'
        f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:10px;'
        f'color:rgba(255,255,255,0.55);letter-spacing:0.08em;">{progress_pct}</span>'
        f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:10px;'
        f'color:rgba(255,255,255,0.35);letter-spacing:0.08em;">L{total_laps}</span>'
        f'</div>'
        f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none" aria-label="Lap progress ruler">'
        f'{"".join(rects)}{cursor}'
        f'</svg></div>'
    )


def sc_strip(total_laps: int, sc_laps: list[int], vsc_laps: list[int]) -> str:
    """Per-lap strip showing SC (red), VSC (yellow), green flag (faint).

    Renders a single SVG with one `<rect>` per lap instead of N `<div>` nodes;
    cuts DOM cost from O(laps × 2 styled divs) to one SVG element + N rects on
    long races (~70 laps) without changing the visual.
    """
    if total_laps <= 0:
        return ""
    sc_set = set(sc_laps)
    vsc_set = set(vsc_laps)
    cell_w = 6
    gap = 1
    height = 8
    width = total_laps * (cell_w + gap)
    sc_color = "var(--c-accent, #E8002D)"
    vsc_color = "var(--c-medium, #FFF200)"
    green_color = "rgba(57,181,74,0.45)"
    rects = []
    for lap in range(1, total_laps + 1):
        if lap in sc_set:
            color = sc_color
        elif lap in vsc_set:
            color = vsc_color
        else:
            color = green_color
        x = (lap - 1) * (cell_w + gap)
        rects.append(
            f'<rect x="{x}" y="0" width="{cell_w}" height="{height}" rx="1.5" '
            f'fill="{color}"><title>L{lap}</title></rect>'
        )
    return (
        f'<div class="sc-strip">'
        f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="none" aria-label="Per-lap track status">'
        f'{"".join(rects)}'
        f'</svg></div>'
    )
