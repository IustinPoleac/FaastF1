"""Theme tokens, CSS loader, and Plotly chart theme."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go


COLORS: dict[str, str] = {
    "bg":         "#0F0F0F",
    "surface":    "#1A1A1A",
    "surface_2":  "#212121",
    "line":       "#2A2A2A",
    "text":       "#FFFFFF",
    "text_2":     "#9E9E9E",
    # 4.5:1+ on #0F0F0F (WCAG AA for normal text); was #6E6E6E (~3.8:1, fail).
    "text_3":     "#8C8C8C",
    "accent":     "#E8002D",
    "accent_hot": "#FF1801",
    # SOFT compound is intentionally a brighter red than the brand accent so
    # legends and tags don't visually merge with accent UI chrome.
    "soft":       "#FF1E40",
    "medium":     "#FFF200",
    "hard":       "#EBEBEB",
    "inter":      "#39B54A",
    "wet":        "#0067FF",
    # Semantic "stay / negative-direction" colour for diverging encodings
    # (pit-vs-stay, gained-vs-lost). Teal rather than green so the red↔this
    # pairing stays distinguishable under red-green colour-vision deficiency.
    "stay":       "#22B8CF",
}

COMPOUND_COLOR: dict[str, str] = {
    "SOFT":         COLORS["soft"],
    "MEDIUM":       COLORS["medium"],
    "HARD":         COLORS["hard"],
    "INTERMEDIATE": COLORS["inter"],
    "WET":          COLORS["wet"],
}

COMPOUND_NAMES: dict[int, str] = {
    0: "No pit",
    1: "SOFT",
    2: "MEDIUM",
    3: "HARD",
}

# Pattern shapes for accessibility (used as Plotly marker patterns).
# A second, non-color channel so compounds remain distinguishable under any
# colour-vision deficiency. Applied to bar/area traces via marker.pattern.shape.
COMPOUND_PATTERN: dict[str, str] = {
    "SOFT":         "",     # solid
    "MEDIUM":       "/",    # diagonal
    "HARD":         ".",    # dotted
    "INTERMEDIATE": "x",    # cross-hatch
    "WET":          "+",    # plus
}


def compound_pattern(compound: str) -> str:
    """Plotly pattern shape for a compound (solid '' fallback for unknowns)."""
    return COMPOUND_PATTERN.get(str(compound).upper(), "")

# Matched against the team name in the race data, so a driver always gets the
# colour of the team they drove for in THAT race. First match wins.
_TEAM_COLORS: list[tuple[str, str]] = [
    ("racing bulls", "#6C98FF"), ("alphatauri", "#5E8FAA"), ("rb f1", "#6C98FF"),
    ("red bull", "#3671C6"), ("mercedes", "#27F4D2"), ("ferrari", "#E80020"),
    ("mclaren", "#FF8000"), ("aston martin", "#229971"), ("alpine", "#00A1E8"),
    ("williams", "#64C4FF"), ("haas", "#B6BABD"), ("sauber", "#52E252"),
    ("alfa romeo", "#C92D4B"), ("audi", "#F50537"), ("cadillac", "#909090"),
    ("renault", "#FFF500"), ("racing point", "#F596C8"),
]


def team_color(team: str) -> str:
    name = str(team).lower()
    if name == "rb":
        return "#6C98FF"
    return next((color for key, color in _TEAM_COLORS if key in name), COLORS["text_3"])


def driver_colors(df: pd.DataFrame) -> dict[str, str]:
    """{driver code: team colour} from a laps or results frame."""
    col = next((c for c in ("Team", "TeamName", "Constructor") if c in df.columns), None)
    if col is None or "Driver" not in df.columns:
        return {}
    return {d: team_color(t) for d, t in df.dropna(subset=[col]).groupby("Driver")[col].last().items()}


def _root_block() -> str:
    return f""":root {{
  --c-bg: {COLORS['bg']};
  --c-surface: {COLORS['surface']};
  --c-surface-2: {COLORS['surface_2']};
  --c-line: {COLORS['line']};
  --c-text: {COLORS['text']};
  --c-text-2: {COLORS['text_2']};
  --c-text-3: {COLORS['text_3']};
  --c-accent: {COLORS['accent']};
  --c-accent-hot: {COLORS['accent_hot']};
  --c-soft: {COLORS['soft']};
  --c-medium: {COLORS['medium']};
  --c-hard: {COLORS['hard']};
  --c-inter: {COLORS['inter']};
  --c-wet: {COLORS['wet']};
}}"""


_CSS_PATH = Path(__file__).parent / "styles.css"
_CACHED_CSS_BLOCK: str | None = None
_CACHED_CSS_MTIME: float | None = None


def get_custom_css() -> str:
    """Return full <style> block: token :root + static CSS file content.

    The static CSS file is read once per session (cached on the first call) so
    Streamlit reruns don't pay the disk-read cost on every keystroke. The cache
    is invalidated automatically if styles.css mtime changes (dev convenience).
    """
    global _CACHED_CSS_BLOCK, _CACHED_CSS_MTIME
    try:
        mtime = _CSS_PATH.stat().st_mtime
    except OSError:
        mtime = None
    if _CACHED_CSS_BLOCK is None or mtime != _CACHED_CSS_MTIME:
        static_css = _CSS_PATH.read_text(encoding="utf-8")
        _CACHED_CSS_BLOCK = f"<style>\n{_root_block()}\n{static_css}\n</style>"
        _CACHED_CSS_MTIME = mtime
    return _CACHED_CSS_BLOCK


# ── Plotly theme ──────────────────────────────────────────────────────────
PLOTLY_THEME: dict = {
    "template":      "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor":  "rgba(0,0,0,0)",
    "font":    {"family": "Titillium Web, sans-serif", "color": COLORS["text_2"], "size": 12},
    "margin":  {"l": 50, "r": 20, "t": 20, "b": 40},
    "colorway": [COLORS["accent"], COLORS["medium"], COLORS["hard"],
                 COLORS["inter"], COLORS["wet"], COLORS["text_2"]],
    "xaxis": {
        "gridcolor": COLORS["line"], "zerolinecolor": COLORS["line"],
        "linecolor": COLORS["line"], "tickfont": {"family": "JetBrains Mono", "size": 10},
    },
    "yaxis": {
        "gridcolor": COLORS["line"], "zerolinecolor": COLORS["line"],
        "linecolor": COLORS["line"], "tickfont": {"family": "JetBrains Mono", "size": 10},
    },
    "legend":     {"bgcolor": "rgba(0,0,0,0)", "bordercolor": COLORS["line"]},
    "hoverlabel": {"bgcolor": COLORS["surface_2"], "bordercolor": COLORS["accent"],
                   "font": {"family": "JetBrains Mono", "color": "#fff"}},
}


def apply_theme(fig: go.Figure, height: int | None = None) -> go.Figure:
    layout = {k: v for k, v in PLOTLY_THEME.items() if k not in ("xaxis", "yaxis")}
    if height:
        layout["height"] = height
    fig.update_layout(**layout)
    fig.update_xaxes(**PLOTLY_THEME["xaxis"])
    fig.update_yaxes(**PLOTLY_THEME["yaxis"])
    return fig


def empty_fig(message: str = "No data for this view", height: int = 320) -> go.Figure:
    """A themed placeholder figure with a centred message instead of a blank plot.

    Used as the guard return for chart builders when the underlying data is
    missing, so the user sees an explanation rather than an empty axis box.
    """
    fig = go.Figure()
    fig.add_annotation(
        text=message, x=0.5, y=0.5, xref="paper", yref="paper",
        showarrow=False,
        font={"family": "JetBrains Mono", "size": 13, "color": COLORS["text_3"]},
    )
    fig.update_layout(
        xaxis={"visible": False}, yaxis={"visible": False},
    )
    return apply_theme(fig, height=height)


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Best-effort hex -> rgba(); falls back to neutral gray on malformed input."""
    h = (hex_color or "").lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return f"rgba(136,136,136,{alpha})"
    try:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError:
        return f"rgba(136,136,136,{alpha})"
    return f"rgba({r},{g},{b},{alpha})"


# Display-name remap for column tooltips and friendly labels
DISPLAY_NAMES: dict[str, str] = {
    "KF_DegRate":      "Deg rate (Kalman)",
    "KF_BasePace":     "Base pace (Kalman)",
    "KF_Residual":     "Pace residual",
    "KF_DegCliff":     "Cliff event",
    "WillPitInN":      "Pit window",
    "NextCompound":    "Next compound",
    # TyreAge is the dashboard-derived value (resets per stint, 1-indexed).
    # TyreLife is FastF1's raw column (cumulative laps on the tyre set).
    "TyreAge":         "Tyre age (stint)",
    "TyreLife":        "Tyre life (set)",
    "LapTimeSeconds":  "Lap time",
    "LapTimeDelta":    "Pace lost this stint",
    "LapsRemaining":   "Laps remaining",
    "RaceProgress":    "Race progress",
    "StopsMade":       "Stops already made",
    "NeedsCompoundChange": "Still owes a compound change",
    "FieldPitsLast3":  "Rivals pitting now",
    "PositionsLostIfPit": "Places lost if pitting",
    "GapAhead":        "Gap ahead",
    "GapBehind":       "Gap behind",
    "TeammateAge":     "Teammate tyre age",
    "FuelLoad":        "Fuel load",
    "TrackTemp":       "Track temp",
    "SafetyCar":       "Safety Car",
    "VSC":             "VSC",
    "UndercutOpportunity": "Undercut score",
    "CircuitDegMultiplier": "Circuit deg mult.",
    "Compound_SOFT":   "Compound: Soft",
    "Compound_MEDIUM": "Compound: Medium",
    "Compound_HARD":   "Compound: Hard",
    "DegRate":         "Deg rate (OLS)",
    "Position":        "Position",
    "LapNumber":       "Lap",
    "StintPosition":   "Stint started at",
    "PaceNorm":        "Pace vs field",
    "PaceNormChange":  "Pace vs field, last 4 laps",
    "OwnTrend":        "Own lap times, last 2 laps",
    "Compound_INTERMEDIATE": "Compound: Intermediate",
    "Compound_WET":    "Compound: Wet",
    "PositionChange3": "Places won or lost, last 3 laps",
    "GapAheadChange":  "Gap ahead, last 3 laps",
    "NeutralLaps":     "Laps behind the safety car",
    "SinceNeutral":    "Laps since the last safety car",
    "NeutralPitShare": "Rivals who used this safety car",
    "PitShareLastLap": "Rivals pitting this lap",
    "AgeVsField":      "Tyre age vs field",
    "StopsVsField":    "Stops vs field",
    "MoreStopsShare":  "Rivals with more stops",
    "AgeRankCompound": "Tyre age rank on this compound",
    "SameCompoundShare": "Rivals on this compound",
    "ExpectedAge":     "Age at which others changed",
    "StopAgeGap":      "Age vs when others changed",
    "StopsOffCompound": "Rivals who left this compound",
    "RejoinGap":       "Clear road after a stop",
    "AheadAge":        "Tyre age of the car ahead",
    "AheadStops":      "Stops of the car ahead",
    "AheadJustPitted": "Car ahead just stopped",
    "BehindAge":       "Tyre age of the car behind",
    "BehindStops":     "Stops of the car behind",
    "BehindJustPitted": "Car behind just stopped",
    "ThreatBehind":    "Fresh tyres close behind",
    "TeamJustPitted":  "Teammate just stopped",
    "TeamStopsDiff":   "Stops of the teammate",
    "FieldSlow":       "Track slower than its best",
    "FieldTrend3":     "Field pace, last 3 laps",
    "WetShare":        "Rivals on wet tyres",
    "WetShareChange3": "Rivals changing to wet tyres",
    "SameTypeShare":   "Rivals on the same kind of tyre",
    "OtherTypeGain":   "Slick or wet tyre faster",
}


def display_name(col: str) -> str:
    """Human-friendly column label, falling back to original name."""
    return DISPLAY_NAMES.get(col, col)
