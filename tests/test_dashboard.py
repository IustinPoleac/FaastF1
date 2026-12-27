"""Opens every tab of the dashboard on a dry and on a wet race, without the internet."""

import json

import pandas as pd
import pytest
from conftest import ROOT, SITE_DATA, published
from streamlit.testing.v1 import AppTest

RACES = ["Austrian Grand Prix", "Bahrain Grand Prix"]
TABS = ["01 OVERVIEW", "02 WEEKEND", "03 STRATEGY", "04 TYRE WEAR", "05 PIT PREDICTOR", "06 TYRE CHOICE", "07 POSITIONS",
        "08 HEAD-TO-HEAD", "09 WHY THE MODEL SAYS SO", "10 SEASON", "11 AI STRATEGIST"]


@pytest.fixture
def app(race_cache, monkeypatch):
    import streamlit as st

    from src.app.dashboard import session, sidebar
    from src.data import fetcher, jolpica, qualifying, standings

    def no_archive(*_, **__):
        raise ConnectionError("the archive needs a login")

    season = json.loads((SITE_DATA / "seasons" / "2026.json").read_text(encoding="utf-8"))
    index = json.loads((SITE_DATA / "races.json").read_text(encoding="utf-8"))
    names = [r["event"] for r in sorted(index, key=lambda r: r["date"]) if r["year"] == 2026]
    calendar = pd.DataFrame({"EventName": names, "RoundNumber": range(1, len(names) + 1)})
    results = pd.DataFrame([{
        "Year": 2026, "Round": n + 1, "RaceName": names[n], "RaceDate": pd.Timestamp("2026-03-08"), "SessionType": "Race",
        "Driver": d["code"], "FullName": d["name"], "Constructor": d["team"], "Position": place, "GridPosition": place,
        "Points": d["perRace"][n], "Status": "Finished", "FastestLap": 0, "PositionsGained": 0,
    } for d in season["drivers"] for n, place in enumerate(d["finishes"]) if isinstance(place, int)])
    quali = {names.index(event) + 1: published(slug, ".detail")["quali"] for event, slug in zip(RACES, ("2026-austrian", "2026-bahrain"))}

    st.cache_data.clear()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("FAASTF1_API_URL", raising=False)
    monkeypatch.setattr(sidebar, "get_race_schedule", lambda year: names)
    monkeypatch.setattr(sidebar, "LATEST_SEASON", 2026)
    monkeypatch.setattr(session, "get_race_schedule", lambda year: names)
    monkeypatch.setattr(fetcher, "load_session", no_archive)
    monkeypatch.setattr(qualifying, "is_sprint_weekend", lambda *_: False)
    monkeypatch.setattr("fastf1.get_event_schedule", lambda *_, **__: calendar)
    monkeypatch.setattr(jolpica, "qualifying", lambda year: quali)
    monkeypatch.setattr("src.app.dashboard.tabs.season_standings.load_season_results", lambda year: standings._mark_dnf(results))
    return AppTest.from_file(str(ROOT / "src" / "app" / "dashboard" / "main.py"), default_timeout=120).run()


def _pick(app, label: str, value: str):
    next(s for s in app.selectbox if s.label == label).set_value(value)
    app.run()
    assert not app.exception, app.exception[0].value
    assert not app.error, app.error[0].value
    return app


def _words(tab) -> str:
    return " ".join([*(m.value for m in tab.markdown), *(c.value for c in tab.caption), *(w.value for w in tab.warning)])


def test_starts_with_an_explanation_instead_of_a_random_race(app):
    assert not app.exception
    assert not app.tabs
    assert "when drivers are likely" in " ".join(m.value for m in app.markdown)


@pytest.mark.parametrize("race", RACES)
def test_every_tab_shows_the_race(app, race):
    _pick(app, "Race", race)
    tabs = {t.label: t for t in app.tabs}
    assert list(tabs) == TABS
    for label, tab in tabs.items():
        words = _words(tab)
        assert len(words) > 80, label
        assert "Chart error" not in words and "could not be drawn" not in words, label

    _pick(app, "Driver", "VER")
    tabs = {t.label: t for t in app.tabs}
    assert "unavailable" not in _words(tabs["02 WEEKEND"])
    assert "Pit Exit Simulator" in _words(tabs["05 PIT PREDICTOR"])
    assert "ANTHROPIC_API_KEY not set" in _words(tabs["11 AI STRATEGIST"])


def test_wet_race_says_what_the_model_cannot_do(app):
    _pick(app, "Race", RACES[1])
    assert any("Wet race" in c.value for c in app.caption)
    _pick(app, "Race", RACES[0])
    assert not any("Wet race" in c.value for c in app.caption)


def test_pit_exit_moves_with_the_slider(app):
    _pick(app, "Race", RACES[0])
    _pick(app, "Driver", "VER")
    slider = next(s for s in app.slider if s.label == "Sim lap")
    slider.set_value(15)
    app.run()
    assert not app.exception
    assert "if pit at L15" in " ".join(m.value for m in app.markdown)


def test_a_race_without_data_is_explained(app, monkeypatch):
    monkeypatch.setattr("src.data.races.load_race_session", lambda *_: (_ for _ in ()).throw(ConnectionError("no feed")))
    next(s for s in app.selectbox if s.label == "Race").set_value("Monaco Grand Prix")
    app.run()
    assert not app.exception
    assert "Failed to load this session" in app.error[0].value
