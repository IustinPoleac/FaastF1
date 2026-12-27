"""
Plain-English help system for FaastF1.

Provides two things:
  1. GLOSSARY — a central dict of every technical term the app uses,
     with a one-sentence plain-English definition.
  2. UI helpers — tab_intro(), concept_tip(), glossary_expander()
     that any tab can call to add contextual explanations.

Design principle: the explanation appears *next to* the thing it explains,
not in a separate help page nobody reads.
"""

from __future__ import annotations

import streamlit as st
from .theme import COLORS

# ---------------------------------------------------------------------------
# Central glossary
# All terms that could confuse someone unfamiliar with F1 or ML.
# ---------------------------------------------------------------------------

GLOSSARY: dict[str, str] = {
    # ── F1 concepts ──────────────────────────────────────────────────────────
    "Pit stop": (
        "A planned pause during the race where the car pulls into the team's garage "
        "to change tyres. Takes about 2–3 seconds for the tyre change itself, but the "
        "driver loses roughly 20–25 seconds compared to staying on track."
    ),
    "Tyre compound": (
        "Pirelli makes three dry-weather tyre types: SOFT (fastest but wears out quickly), "
        "MEDIUM (balanced), and HARD (slowest but lasts longest). Each race, teams choose "
        "how many stops to make and in what order to use the compounds."
    ),
    "Tyre age": (
        "How many laps the driver has completed on the current set of tyres. "
        "Older tyres are slower and more likely to fail. At around 25–30 laps on a SOFT, "
        "or 40+ laps on a HARD, most teams start thinking about pitting."
    ),
    "Stint": (
        "The stretch of laps a driver completes between pit stops (or from the start "
        "to the first stop, or from the last stop to the finish). A one-stop race has "
        "two stints; a two-stop race has three."
    ),
    "Undercut": (
        "A tactical move where you pit *before* the car ahead of you. Fresh tyres let "
        "you lap faster during the time they're still on old rubber — if the gap is small "
        "enough, you can emerge from your pit stop ahead of them."
    ),
    "Overcut": (
        "The opposite of an undercut — you stay out while the car ahead pits, using "
        "track position and lighter fuel to bank fast laps. Works when the safety car "
        "is likely to come out, or when your old tyres still have strong pace."
    ),
    "Two-compound rule": (
        "FIA rules require every driver to use at least two different tyre compounds "
        "during a dry race. This prevents teams from simply starting on the fastest tyre "
        "and never stopping."
    ),
    "Safety Car (SC)": (
        "A road car that enters the track to neutralise the race after an "
        "accident or debris. All cars slow down and follow it in a queue. "
        "Teams almost always pit under SC because the time cost drops from ~25s to ~13s."
    ),
    "Virtual Safety Car (VSC)": (
        "Similar to the Safety Car, but no physical car enters the track. Drivers must "
        "stay above a minimum lap time. A stop costs less than at racing speed, though "
        "usually more than under a full Safety Car."
    ),
    "Deg rate": (
        "How fast the tyres are wearing out, measured in seconds of lap-time lost per lap. "
        "A deg rate of 0.15 s/lap means the driver loses 1.5 s of pace every 10 laps just "
        "from tyre wear, even if everything else stays the same."
    ),
    "Deg cliff": (
        "The point where tyre wear suddenly accelerates — lap times drop sharply instead "
        "of gradually. Once a cliff is detected, a pit stop in the next 2–3 laps is almost "
        "always the right call."
    ),
    "Gap ahead / Gap behind": (
        "The time gap in seconds to the car immediately in front of or behind this driver. "
        "Under about 2.5 s an undercut is possible; more than about 22 s behind means the "
        "driver can stop without losing a place."
    ),
    "Fuel load": (
        "How much fuel the car is carrying. Cars start with ~110 kg and finish close to empty. "
        "Lighter cars are faster: a full tank costs very roughly 3 s a lap compared with "
        "the end of the race, which hides part of the tyre wear."
    ),

    # ── Model / ML concepts ──────────────────────────────────────────────────
    "Pit probability": (
        "The XGBoost model's estimate of how likely this driver is to make a pit stop "
        "within the next 3 laps. 0% means very unlikely, 100% means almost certain. "
        "From 25% a stop is called likely: that is about three times the normal risk. "
        "From 50% the call is box: a stop is then more likely than not."
    ),
    "XGBoost": (
        "A machine-learning algorithm that learns patterns from thousands of historical "
        "F1 laps (2021–2025). It found relationships between tyre age, gaps, laps remaining, "
        "and when teams actually pitted — and uses those patterns to predict future stops."
    ),
    "Confidence": (
        "How decisive the model is. High confidence means the model strongly favours one "
        "outcome over others. Low confidence means the situation is ambiguous — the model "
        "is uncertain and its prediction should be treated with more caution."
    ),
    "Prediction set": (
        "Instead of a single answer, this shows *all* tyre compounds the model considers "
        "plausible at the chosen confidence level. A set of {MEDIUM, HARD} means the model "
        "is sure it won't be SOFT, but can't decide between the other two."
    ),
    "SHAP value": (
        "A way to explain *why* the model made a specific prediction. Each feature "
        "(tyre age, gap, fuel load, etc.) gets a score showing whether it pushed the "
        "prediction toward 'pit' or away from it, and by how much."
    ),
    "Feature importance": (
        "A ranking of which inputs the model relies on most across *all* predictions. "
        "The top features are the strongest predictors of whether a pit stop will happen — "
        "they matter more than the others regardless of the specific situation."
    ),
    "Kalman filter": (
        "A mathematical smoothing technique borrowed from aerospace engineering. Here it "
        "filters out random lap-time variation (traffic, track evolution, driver mistakes) "
        "to give a cleaner reading of the underlying tyre degradation trend."
    ),
    "Conformal prediction": (
        "A method that turns raw probabilities into a set of plausible outcomes, sized on "
        "races the model never saw. It is calibrated separately for laps before a stop and "
        "laps without one. If a new season differs from the past, coverage can drop below target."
    ),
    "RAG (Retrieval-Augmented Generation)": (
        "The AI Strategist searches a knowledge base of F1 regulations and historical race "
        "summaries before answering. This grounds its answers in specific facts rather than "
        "general language model knowledge — reducing hallucinations."
    ),
    "Drift (data drift)": (
        "When the patterns in new race data start to differ from the data the model was "
        "trained on. Drift is normal — new teams, new tyre specs, new circuits — and is the "
        "main reason ML models need periodic retraining."
    ),
}


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def tab_intro(title: str, plain: str, details: str = "") -> None:
    """Render a short plain-English intro at the top of a tab.

    Args:
        title:   Bold headline (what this tab shows).
        plain:   One sentence for someone who doesn't know F1.
        details: Optional second sentence with more technical detail.
    """
    detail_html = (
        f'<span style="color:{COLORS["text_3"]};"> {details}</span>'
        if details else ""
    )
    st.markdown(
        f'<p style="font-size:13px;color:{COLORS["text_2"]};'
        f'margin:-4px 0 14px;line-height:1.6;">'
        f'<strong style="color:{COLORS["text"]};">{title}.</strong> '
        f'{plain}{detail_html}</p>',
        unsafe_allow_html=True,
    )


def concept_tip(term: str, *, label: str | None = None) -> None:
    """Render a small inline '?' tooltip for a glossary term.

    Shows a collapsed expander with the plain-English definition.
    Use next to any KPI or label that has a technical name.

    Args:
        term:  Key in GLOSSARY.
        label: Override display text (default: the term itself).
    """
    definition = GLOSSARY.get(term)
    if not definition:
        return
    display = label or term
    with st.expander(f'ⓘ  What is "{display}"?', expanded=False):
        st.markdown(
            f'<p style="font-size:12px;color:{COLORS["text_2"]};line-height:1.6;">'
            f"{definition}</p>",
            unsafe_allow_html=True,
        )


def glossary_expander(terms: list[str] | None = None) -> None:
    """Render a collapsible glossary section for the given terms (or all terms).

    Args:
        terms: List of GLOSSARY keys to include. None = show all.
    """
    keys = terms if terms is not None else sorted(GLOSSARY.keys())
    present = [(k, GLOSSARY[k]) for k in keys if k in GLOSSARY]
    if not present:
        return

    with st.expander("Glossary — terms used on this page", expanded=False):
        for term, definition in present:
            st.markdown(
                f'<div style="margin-bottom:10px;">'
                f'<span style="font-weight:600;color:{COLORS["text"]};">{term}</span>'
                f'<span style="font-size:12px;color:{COLORS["text_2"]};"> — {definition}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )


def plain_label(technical: str, plain: str) -> str:
    """Return '{plain} ({technical})' for labels shown to mixed audiences.

    Keeps the technical name for experts while explaining it for newcomers.
    Example: plain_label("TyreAge", "Laps on current tyres") → "Laps on current tyres (TyreAge)"
    """
    return f"{plain}"


def race_explainer(gp: str, season: int, total_laps: int, n_drivers: int) -> None:
    """One-paragraph plain-English context for a race, shown in the overview."""
    st.markdown(
        f'<div style="background:{COLORS["surface"]};border:1px solid {COLORS["line"]}; '
        f'border-radius:6px;padding:12px 16px;margin-bottom:16px;">'
        f'<p style="margin:0;font-size:12px;color:{COLORS["text_2"]};line-height:1.7;">'
        f'<strong style="color:{COLORS["text"]};">About this race.</strong> '
        f'The {season} {gp} was a {total_laps}-lap Formula 1 race with {n_drivers} drivers. '
        f'Use the tabs above to explore tyre strategies, pit stop timing, and driver performance. '
        f'The model predicts when each driver is likely to stop for new tyres based on '
        f'their tyre age, pace, and gap to the cars around them. '
        f'<span style="color:{COLORS["text_3"]};">Hover over any chart for lap-by-lap details. '
        f'Use the driver selector in the sidebar to focus on one driver.</span>'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )
