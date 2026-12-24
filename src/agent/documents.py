"""
Document library for the RAG strategist.

Two document sources:
  1. F1 regulations + strategy theory (hardcoded, stable knowledge)
  2. Race summaries (generated on-demand from SessionData or warehouse)

Both are chunked into short passages so ChromaDB can retrieve the most
relevant snippet for a given query, rather than returning entire documents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
    from src.app.dashboard.session import SessionData


@dataclass
class Document:
    id: str
    text: str
    metadata: dict


# ---------------------------------------------------------------------------
# Static knowledge base — F1 regulations and strategy patterns
# ---------------------------------------------------------------------------

REGULATIONS: list[Document] = [
    Document(
        id="reg_two_compound",
        text=(
            "The two-compound rule (FIA Sporting Regulations): in a dry race, "
            "every driver must use at least two different tyre compounds. Teams must "
            "bring tyres nominated by Pirelli for each event. Failure to comply results "
            "in disqualification."
        ),
        metadata={"category": "regulation", "topic": "tyres"},
    ),
    Document(
        id="reg_pit_lane",
        text=(
            "The pit lane speed limit is 80 km/h at most circuits and 60 km/h where the lane is tight, such as Monaco. "
            "The time lost in a pit stop including the speed limit sections is typically "
            "20–25 seconds. At Monaco it is ~25–28 s due to the narrow pit entry."
        ),
        metadata={"category": "regulation", "topic": "pit_stop"},
    ),
    Document(
        id="reg_safety_car",
        text=(
            "Under a Safety Car (SC) the pit lane normally stays open. A stop then costs roughly "
            "13 s instead of about 22 s, because the cars on track are lapping slowly. Under a "
            "Virtual Safety Car (VSC) the saving is smaller, with a stop costing roughly 16 s. "
            "These are the cheapest windows of a race, so most teams within reach of a stop use them."
        ),
        metadata={"category": "regulation", "topic": "safety_car"},
    ),
    Document(
        id="strat_undercut",
        text=(
            "Undercut strategy: pit one lap before a rival to use the tyre performance "
            "advantage of fresh rubber to post fast laps while the rival is still in "
            "traffic on old tyres. Effective when: gap to car ahead < 2.5 s, fresh tyres "
            "give at least 0.5 s/lap advantage, and the driver can clear the rival before "
            "they pit. Stops working if the pit window takes longer than the tyre advantage."
        ),
        metadata={"category": "strategy", "topic": "undercut"},
    ),
    Document(
        id="strat_overcut",
        text=(
            "Overcut strategy: stay out longer than a rival who pits, using track position "
            "and lighter fuel load to post fast laps while they are in the pit lane. Effective "
            "when: the car ahead pits and loses 20+ s, the overcut driver has 3+ s gap behind, "
            "and the current tyres still have 5+ laps of pace. Becomes riskier on high-deg "
            "circuits where old tyre pace drops sharply."
        ),
        metadata={"category": "strategy", "topic": "overcut"},
    ),
    Document(
        id="strat_one_stop",
        text=(
            "One-stop strategy: one tyre change during the race, typically MEDIUM→HARD or "
            "SOFT→HARD. Favoured on low-degradation circuits (Monaco, Baku, Abu Dhabi). "
            "Requires a hard compound that can run 35-50 laps. Risk: if the hard tyre "
            "degrades faster than expected, the window for a second stop may close."
        ),
        metadata={"category": "strategy", "topic": "one_stop"},
    ),
    Document(
        id="strat_two_stop",
        text=(
            "Two-stop strategy: two tyre changes, e.g. SOFT→MEDIUM→HARD or "
            "MEDIUM→SOFT→MEDIUM. Favoured on high-deg circuits (Bahrain, Spain, Qatar). "
            "Faster total pace but gives up track position twice. Typically 5–8 s quicker "
            "in pure pace than a one-stop on high-deg circuits."
        ),
        metadata={"category": "strategy", "topic": "two_stop"},
    ),
    Document(
        id="strat_deg_cliff",
        text=(
            "Tyre deg cliff: when lap times suddenly increase by >0.3 s/lap beyond the "
            "linear degradation trend, the tyre has hit its performance cliff. This is "
            "detected by the Kalman filter (KF_DegCliff flag). Once a cliff is detected, "
            "pitting within 2–3 laps is almost always optimal to avoid further time loss."
        ),
        metadata={"category": "strategy", "topic": "deg_cliff"},
    ),
    Document(
        id="strat_compound_choice",
        text=(
            "Compound performance delta: SOFT typically 0.6–0.9 s/lap faster than MEDIUM, "
            "MEDIUM typically 0.4–0.7 s/lap faster than HARD on a fresh tyre. These deltas "
            "narrow as the tyre ages. At 20+ laps, MEDIUM and HARD are often within 0.1 s/lap. "
            "Pirelli's mandatory compound range ensures at least two compounds appear in every race."
        ),
        metadata={"category": "strategy", "topic": "compounds"},
    ),
    Document(
        id="strat_track_temp",
        text=(
            "Track temperature significantly affects tyre behaviour. Above 45°C, SOFT tyres "
            "degrade 30–40% faster than at 30°C. HARD tyres are more temperature-stable. "
            "If track temp rises during a race (common in afternoon races), a driver on SOFT "
            "tyres will see accelerating degradation even without tyre age increasing."
        ),
        metadata={"category": "strategy", "topic": "track_conditions"},
    ),
]


# ---------------------------------------------------------------------------
# Dynamic documents — generated from live race data
# ---------------------------------------------------------------------------

def build_race_summary(season: int, gp: str, feat_df: "pd.DataFrame") -> Document:
    """Generate a race summary document from the feature DataFrame."""
    if feat_df is None or feat_df.empty:
        return Document(
            id=f"race_{season}_{gp.replace(' ', '_')}",
            text=f"{season} {gp}: No data available.",
            metadata={"category": "race_summary", "year": season, "event": gp},
        )

    total_laps = int(feat_df["LapNumber"].max()) if "LapNumber" in feat_df.columns else "?"
    drivers = feat_df["Driver"].dropna().unique().tolist() if "Driver" in feat_df.columns else []
    sc_laps = feat_df[feat_df["SafetyCar"] == 1]["LapNumber"].unique().tolist() if "SafetyCar" in feat_df.columns else []
    avg_temp = round(feat_df["TrackTemp"].mean(), 1) if "TrackTemp" in feat_df.columns else "?"

    # Compound usage per driver
    compound_summaries = []
    if "Driver" in feat_df.columns and "Compound" in feat_df.columns:
        for drv in drivers[:6]:  # cap at 6 to keep doc short
            drv_df = feat_df[feat_df["Driver"] == drv]
            compounds = drv_df.groupby("Compound").size().sort_values(ascending=False)
            compound_str = ", ".join(
                f"{comp} ({laps}L)" for comp, laps in compounds.items()
            )
            compound_summaries.append(f"{drv}: {compound_str}")

    sc_text = f"Safety car on laps {sc_laps[:5]}." if sc_laps else "No safety car."

    text = (
        f"{season} {gp} race summary: {total_laps} laps, avg track temp {avg_temp}°C. "
        f"{sc_text} "
        f"Driver compound usage: {'; '.join(compound_summaries) or 'N/A'}."
    )

    return Document(
        id=f"race_{season}_{gp.replace(' ', '_')}",
        text=text,
        metadata={"category": "race_summary", "year": season, "event": gp},
    )


def build_prediction_context(
    driver: str,
    lap: int,
    compound: str,
    tyre_age: int,
    pit_prob: float,
    compound_rec: str,
    confidence: float,
    pred_set: list[str],
) -> str:
    """Build a plain-text block summarising the current model output for the agent prompt."""
    return (
        f"Current model prediction for {driver} on lap {lap}:\n"
        f"  Tyre: {compound} (age {tyre_age} laps)\n"
        f"  Pit probability (next 3 laps): {pit_prob:.1%}\n"
        f"  Recommended compound if pitting: {compound_rec}\n"
        f"  Model confidence: {confidence:.1%}\n"
        f"  Conformal prediction set (90% coverage): {', '.join(pred_set)}\n"
    )


def all_static_documents() -> list[Document]:
    return list(REGULATIONS)
