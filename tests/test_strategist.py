"""The AI strategist: what it looks up, and what it sends along with a question."""

from types import SimpleNamespace

import pytest

from src.agent.documents import Document
from src.agent.retriever import build_retriever
from src.agent.strategist import StrategyAgent


@pytest.mark.parametrize(("question", "expected"), [
    ("Should I undercut now?", "Undercut strategy"),
    ("What happens under a safety car?", "Safety Car"),
    ("Do I have to use two different compounds?", "two-compound rule"),
])
def test_finds_the_passage_that_fits(question, expected):
    assert expected.lower() in " ".join(build_retriever().query(question, 2)).lower()


def test_finds_nothing_when_nothing_fits():
    assert build_retriever().query("hello there") == []


def test_knows_the_race_on_screen():
    race = Document("race", "2026 Austrian Grand Prix race summary: 71 laps, no safety car.", {})
    assert build_retriever([race]).query("Tell me about the Austrian Grand Prix", 1) == [race.text]


def test_sends_race_prediction_passages_and_history(monkeypatch):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(text="Box now.")])

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    agent = StrategyAgent()
    assert not agent.available and "unavailable" in agent.ask("Pit?")
    agent._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    before = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    assert agent.ask("Pit?", "61% pit chance", "Lap 21", ["Undercut works."], before) == "Box now."
    *history, last = sent["messages"]
    assert history == before
    assert all(part in last["content"] for part in ("61% pit chance", "Lap 21", "Undercut works.", "Pit?"))


def test_a_failed_call_does_not_leak_the_error():
    agent = StrategyAgent()
    agent._client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: (_ for _ in ()).throw(RuntimeError("secret-key"))))
    answer = agent.ask("Pit?")
    assert "unavailable" in answer and "secret-key" not in answer
