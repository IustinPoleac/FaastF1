"""Tab — AI race strategist: Claude answers questions about the race on screen.

Every question goes out together with three things: the pit model's prediction for the selected
driver, the state of the race, and the passages of the strategy library that fit the question.

Needs an ANTHROPIC_API_KEY and `pip install -r requirements-agent.txt`.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
import streamlit as st

from src.agent.documents import build_prediction_context, build_race_summary
from src.agent.retriever import StrategyRetriever, build_retriever
from src.agent.strategist import build_agent
from src.data.processor import prepare_X_y
from src.models.pitstop import COMPOUND_NAMES, predict_with_uncertainty

from ..models import load_xgb_binary, load_xgb_multi
from ..session import SessionData
from ..theme import COLORS

log = logging.getLogger(__name__)


def render(state: dict, data: SessionData, feat_view: pd.DataFrame) -> None:
    st.markdown(
        f'<div style="font-size:11px;color:{COLORS["text_3"]};letter-spacing:0.08em;'
        'text-transform:uppercase;margin-bottom:12px;">'
        "AI Race Strategist · Claude with a small strategy library"
        "</div>",
        unsafe_allow_html=True,
    )
    if not os.environ.get("ANTHROPIC_API_KEY"):
        st.warning(
            "**ANTHROPIC_API_KEY not set.** Add it to your environment or `.env` file:\n\n"
            "```\nANTHROPIC_API_KEY=sk-ant-...\n```\n\n"
            "Then install the agent dependencies:\n```\npip install -r requirements-agent.txt\n```"
        )
        return
    if "agent" not in st.session_state:
        st.session_state["agent"] = build_agent()
    if not st.session_state["agent"].available:
        st.error("Strategist agent failed to initialise. Check ANTHROPIC_API_KEY.")
        return

    race = _race_context(state, data, feat_view)
    prediction = _prediction_context(state["driver"], feat_view)
    if prediction:
        with st.expander("Current model prediction", expanded=True):
            st.code(prediction, language=None)
    _chat(state, race, prediction, _library(state, data, feat_view))


def _library(state: dict, data: SessionData, feat_view: pd.DataFrame) -> StrategyRetriever:
    """The strategy library with a summary of this race, built once per race."""
    if "agent_retriever" not in st.session_state:
        laps = data.feat_df if feat_view.empty else feat_view
        summary = build_race_summary(season=state["season"], gp=state["gp"], feat_df=laps)
        st.session_state["agent_retriever"] = build_retriever([summary])
    return st.session_state["agent_retriever"]


def _race_context(state: dict, data: SessionData, laps: pd.DataFrame) -> str:
    race = f"{state['season']} {state['gp']}"
    if laps.empty:
        return race
    last = laps.sort_values("LapNumber").iloc[-1]
    flag = " Safety Car active" if last["SafetyCar"] else ""
    return f"{race} — Lap {int(last['LapNumber'])}/{data.total_laps}, track temp {float(last['TrackTemp']):.1f}°C.{flag}"


def _prediction_context(driver: str, laps: pd.DataFrame) -> str:
    """What the models say about the driver's latest lap; empty without one driver or without models."""
    pit, compound = load_xgb_binary(), load_xgb_multi()
    if driver == "All" or laps.empty or pit is None or compound is None:
        return ""
    row = laps.sort_values("LapNumber").tail(1)
    X, _, _ = prepare_X_y(row)
    stop, tyre = predict_with_uncertainty(pit, X, mode="binary"), predict_with_uncertainty(compound, X, mode="multi")
    choice = COMPOUND_NAMES[int(tyre["probs"][0, 1:].argmax()) + 1]
    possible = [COMPOUND_NAMES[i] for i in tyre["pred_set"][0]]
    last = row.iloc[0]
    if bool(last.get("WetRace", False)):  # the tyre model only covers dry races
        choice, possible = "unknown, it rained in this race", []
    return build_prediction_context(
        driver=driver, lap=int(last["LapNumber"]), compound=last["Compound"], tyre_age=int(last["TyreAge"]),
        pit_prob=float(stop["probs"][0, 1]), compound_rec=choice, confidence=float(stop["confidence"][0]), pred_set=possible,
    )


def _suggestions(driver: str) -> None:
    """Questions to start with; a click asks the question on the next run."""
    st.markdown(f'<div style="font-size:11px;color:{COLORS["text_3"]};margin-bottom:8px;">Try asking:</div>', unsafe_allow_html=True)
    questions = [
        f"Should {driver} pit this lap?" if driver != "All" else "Who should pit first?",
        "Explain the undercut opportunity",
        "What does the deg cliff flag mean?",
        "Is a two-stop strategy viable from here?",
    ]
    for column, question in zip(st.columns(len(questions)), questions):
        if column.button(question, width="stretch", key=f"sugg_{question}"):
            st.session_state["_pending_query"] = question
            st.rerun()


def _chat(state: dict, race: str, prediction: str, library: StrategyRetriever) -> None:
    history = st.session_state.setdefault("agent_history", [])
    for turn in history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
    if not history:
        _suggestions(state["driver"])

    question = st.chat_input("Ask a strategy question…") or st.session_state.pop("_pending_query", None)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        passages = library.query(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                answer = st.session_state["agent"].ask(
                    query=question, prediction_context=prediction, race_context=race, retrieved_docs=passages, history=history,
                )
            st.markdown(answer)
            if passages:
                with st.expander("Sources used", expanded=False):
                    for i, passage in enumerate(passages, 1):
                        st.markdown(f"**{i}.** {passage}")
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]

    if history:
        st.markdown("---")
        if st.button("Clear conversation", key="clear_agent_chat"):
            st.session_state["agent_history"] = []
            st.rerun()
