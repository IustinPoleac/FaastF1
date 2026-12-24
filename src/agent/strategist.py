"""
F1 Race Strategist agent — Claude + RAG.

The agent wraps:
  1. A RAG retriever (ChromaDB) that fetches relevant regulations + strategy patterns
  2. An Anthropic Claude call that synthesises retrieved context + current race state

If ANTHROPIC_API_KEY is not set, the module falls back gracefully — the UI
shows a clear configuration message rather than crashing.

Usage:
    agent = StrategyAgent()
    if agent.available:
        response = agent.ask(
            query="Should Hamilton pit now?",
            prediction_context="Lap 32, MEDIUM tyre age 18, pit prob 0.82...",
            race_context="2023 Bahrain GP, track temp 32°C, SC on laps 12-15",
            history=[{"role": "user", "content": "..."}, ...],
        )
"""

from __future__ import annotations

import logging
import os
from typing import Optional

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert F1 race strategist with deep knowledge of tyre management, \
pit stop timing, undercut/overcut mechanics, and the FIA Sporting Regulations.

You have access to:
- Pit stop probabilities from an XGBoost model trained on 2021–2025 F1 data. It predicts what teams usually do, not what is fastest
- Conformal prediction sets showing the plausible tyre compound options at 90% confidence
- Retrieved passages from the F1 Sporting Regulations and strategy theory
- Historical race context

When answering:
1. State a clear recommendation first (pit / stay out / monitor)
2. Cite the specific numbers from the model prediction
3. Reference relevant regulation or strategy principle if applicable
4. Flag uncertainty honestly — the model's confidence score tells you how sure it is
5. Keep answers concise (3–6 sentences for strategy calls, longer for explanatory questions)

You are advising a race engineer in real-time. Be direct, numerical, and decisive."""


class StrategyAgent:
    def __init__(self) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            log.warning(
                "ANTHROPIC_API_KEY not set — strategist agent unavailable. "
                "Set it in your environment or .env file."
            )
            self._client = None
            return

        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
            log.info("Anthropic client initialised")
        except ImportError:
            log.warning(
                "anthropic package not installed. "
                "Install with: pip install -r requirements-agent.txt"
            )
            self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    def ask(
        self,
        query: str,
        prediction_context: str = "",
        race_context: str = "",
        retrieved_docs: list[str] | None = None,
        history: list[dict] | None = None,
        model: str = os.environ.get("FAASTF1_CLAUDE_MODEL", "claude-sonnet-5-6"),
        max_tokens: int = 512,
    ) -> str:
        """Send a strategy question to Claude with RAG context.

        Args:
            query: The user's question.
            prediction_context: Current model prediction summary (from documents.build_prediction_context).
            race_context: Brief race state summary (GP name, lap, conditions).
            retrieved_docs: Passages retrieved from ChromaDB for this query.
            history: Prior conversation turns as {"role": ..., "content": ...} dicts.
            model: Claude model ID.
            max_tokens: Maximum response length.

        Returns:
            Claude's response text, or an error message string.
        """
        if not self.available:
            return (
                "**Strategist unavailable** — set `ANTHROPIC_API_KEY` in your environment "
                "and install `anthropic`: `pip install -r requirements-agent.txt`."
            )

        # Build context block
        context_parts = []
        if race_context:
            context_parts.append(f"**Race context:**\n{race_context}")
        if prediction_context:
            context_parts.append(f"**Model prediction:**\n{prediction_context}")
        if retrieved_docs:
            passages = "\n\n".join(f"- {doc}" for doc in retrieved_docs)
            context_parts.append(f"**Relevant regulations & strategy theory:**\n{passages}")

        context_block = "\n\n".join(context_parts)

        # Build message list
        messages: list[dict] = list(history or [])
        user_message = f"{context_block}\n\n**Question:** {query}" if context_block else query
        messages.append({"role": "user", "content": user_message})

        try:
            response = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=SYSTEM_PROMPT,
                messages=messages,
            )
            return response.content[0].text
        except Exception as exc:
            log.exception("Claude API call failed: %s", exc)
            return "**The strategist is unavailable right now.** Please try again; details are in the server log."


def build_agent() -> StrategyAgent:
    return StrategyAgent()
