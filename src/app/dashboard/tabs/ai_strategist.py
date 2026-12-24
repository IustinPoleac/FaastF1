"""Tab — AI Race Strategist (Claude + RAG).

Renders a chat interface where the user can ask strategy questions in natural
language. Each response is grounded in:
  - The current XGBoost pit stop prediction for the selected driver
  - Retrieved passages from F1 regulations and strategy theory
  - The loaded race's lap data (compound, tyre age, gaps, conditions)

Requires: ANTHROPIC_API_KEY env var + pip install -r requirements-agent.txt
"""

from __future__ import annotations

import logging
import os

import streamlit as st

from ..session import SessionData
from ..theme import COLORS


log = logging.getLogger(__name__)


def render(state: dict, data: SessionData, feat_view) -> None:
    _render_agent_tab(state, data, feat_view)


def _render_agent_tab(state: dict, data: SessionData, feat_view) -> None:
    import pandas as pd

    st.markdown(
        f'<div style="font-size:11px;color:{COLORS["text_3"]};letter-spacing:0.08em;'
        f'text-transform:uppercase;margin-bottom:12px;">'
        "AI Race Strategist · Claude + RAG · Powered by Anthropic"
        "</div>",
        unsafe_allow_html=True,
    )

    # --- Setup check ---
    api_key_set = bool(os.environ.get("ANTHROPIC_API_KEY"))
    chroma_available = _check_chromadb()

    if not api_key_set:
        st.warning(
            "**ANTHROPIC_API_KEY not set.** Add it to your environment or `.env` file:\n\n"
            "```\nANTHROPIC_API_KEY=sk-ant-...\n```\n\n"
            "Then install the agent dependencies:\n```\npip install -r requirements-agent.txt\n```"
        )
        return

    if not chroma_available:
        st.warning(
            "**chromadb not installed.** Run:\n```\npip install -r requirements-agent.txt\n```"
        )
        return

    # --- Lazy-initialise retriever and agent (once per session) ---
    if "agent_retriever" not in st.session_state:
        with st.spinner("Initialising strategy knowledge base…"):
            from src.agent.retriever import build_retriever
            from src.agent.documents import build_race_summary

            extra_docs = []
            if data is not None and feat_view is not None:
                try:
                    feat_df = feat_view if not feat_view.empty else data.feat_df
                    if feat_df is not None and "Compound" not in feat_df.columns and data.laps is not None:
                        feat_df = data.laps
                    doc = build_race_summary(
                        season=state.get("season", ""),
                        gp=state.get("gp", ""),
                        feat_df=feat_df,
                    )
                    extra_docs.append(doc)
                except Exception:
                    log.exception("Race summary failed")

            st.session_state["agent_retriever"] = build_retriever(extra_docs)

    if "agent" not in st.session_state:
        from src.agent.strategist import build_agent
        st.session_state["agent"] = build_agent()

    retriever = st.session_state["agent_retriever"]
    agent = st.session_state["agent"]

    if not agent.available:
        st.error("Strategist agent failed to initialise. Check ANTHROPIC_API_KEY.")
        return

    # --- Current race state summary ---
    driver = state.get("driver", "All")
    season = state.get("season", "")
    gp = state.get("gp", "")

    race_context = f"{season} {gp}"
    prediction_context = ""

    if feat_view is not None and not (hasattr(feat_view, "empty") and feat_view.empty):
        try:
            drv_df = (
                feat_view[feat_view["Driver"] == driver]
                if driver != "All" and "Driver" in feat_view.columns
                else feat_view
            )
            if not drv_df.empty:
                last = drv_df.sort_values("LapNumber").iloc[-1]
                compound = last.get("Compound", "?")
                tyre_age = int(last.get("TyreAge", 0))
                lap = int(last.get("LapNumber", 0))
                track_temp = round(float(last.get("TrackTemp", 0)), 1)
                sc = "Safety Car active" if last.get("SafetyCar", 0) else ""
                race_context = (
                    f"{season} {gp} — Lap {lap}/{data.total_laps}, "
                    f"track temp {track_temp}°C. {sc}"
                )

                # Pull prediction from the loaded models
                try:
                    from src.app.dashboard.models import load_xgb_binary, load_xgb_multi
                    from src.data.processor import prepare_X_y
                    from src.models.pitstop import predict_with_uncertainty, COMPOUND_NAMES
                    from src.agent.documents import build_prediction_context

                    xgb_binary = load_xgb_binary()
                    xgb_multi = load_xgb_multi()
                    if driver != "All" and xgb_binary is not None and xgb_multi is not None:
                        X, _, _ = prepare_X_y(drv_df.sort_values("LapNumber").tail(1))
                        bin_out = predict_with_uncertainty(xgb_binary, X, mode="binary")
                        multi_out = predict_with_uncertainty(xgb_multi, X, mode="multi")
                        pit_prob = float(bin_out["probs"][0, 1])
                        compound_rec = COMPOUND_NAMES[int(multi_out["probs"][0, 1:].argmax()) + 1]
                        confidence = float(bin_out["confidence"][0])
                        pred_set = [COMPOUND_NAMES.get(i, str(i)) for i in multi_out["pred_set"][0]]
                        if bool(last.get("WetRace", False)):  # the tyre model only covers dry races
                            compound_rec, pred_set = "unknown, it rained in this race", []
                        prediction_context = build_prediction_context(
                            driver=driver, lap=lap, compound=compound,
                            tyre_age=tyre_age, pit_prob=pit_prob,
                            compound_rec=compound_rec, confidence=confidence,
                            pred_set=pred_set,
                        )
                except Exception:
                    log.exception("Prediction context failed")
        except Exception:
            log.exception("Race context failed")

    # --- Prediction summary card ---
    if prediction_context:
        with st.expander("Current model prediction", expanded=True):
            st.code(prediction_context, language=None)

    # --- Chat history ---
    if "agent_history" not in st.session_state:
        st.session_state["agent_history"] = []

    history = st.session_state["agent_history"]

    for turn in history:
        role = turn["role"]
        with st.chat_message(role):
            st.markdown(turn["content"])

    # --- Suggested questions (shown when conversation is empty) ---
    if not history:
        st.markdown(
            f'<div style="font-size:11px;color:{COLORS["text_3"]};margin-bottom:8px;">'
            "Try asking:</div>",
            unsafe_allow_html=True,
        )
        suggestions = [
            f"Should {driver} pit this lap?",
            "Explain the undercut opportunity",
            "What does the deg cliff flag mean?",
            "Is a two-stop strategy viable from here?",
        ]
        cols = st.columns(len(suggestions))
        for col, suggestion in zip(cols, suggestions):
            with col:
                if st.button(suggestion, use_container_width=True, key=f"sugg_{suggestion}"):
                    st.session_state["_pending_query"] = suggestion
                    st.rerun()

    # --- Handle pending query from suggestion buttons ---
    query = st.session_state.pop("_pending_query", None)

    # --- Chat input ---
    typed = st.chat_input("Ask a strategy question…")
    if typed:
        query = typed

    if query:
        # Show user message immediately
        with st.chat_message("user"):
            st.markdown(query)
        history.append({"role": "user", "content": query})

        # Retrieve relevant context from RAG
        retrieved = retriever.query(query, n_results=4) if retriever.available else []

        # Call Claude
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                # Pass history without the last user message (it's in the query)
                response = agent.ask(
                    query=query,
                    prediction_context=prediction_context,
                    race_context=race_context,
                    retrieved_docs=retrieved,
                    history=history[:-1],
                )
            st.markdown(response)

            # Show retrieved sources in expander
            if retrieved:
                with st.expander("Sources used", expanded=False):
                    for i, doc in enumerate(retrieved, 1):
                        st.markdown(f"**{i}.** {doc}")

        history.append({"role": "assistant", "content": response})
        st.session_state["agent_history"] = history

    # --- Clear conversation ---
    if history:
        st.markdown("---")
        if st.button("Clear conversation", key="clear_agent_chat"):
            st.session_state["agent_history"] = []
            st.rerun()


def _check_chromadb() -> bool:
    try:
        import chromadb
        return True
    except ImportError:
        return False
