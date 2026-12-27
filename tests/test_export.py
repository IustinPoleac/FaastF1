"""The website's files: do they still follow from the laps, and does nobody look into the future?"""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import SITE_DATA, published

from src.export import files, season
from src.export.race import REASONS, export_race
from src.models.pitstop import fit_pair, load_multiclass

RACES = [("2026-austrian", "Austrian Grand Prix"), ("2026-bahrain", "Bahrain Grand Prix")]
META = ("slug", "year", "round", "event", "place", "country", "circuit", "track", "date", "wet", "tyreData", "pitTime", "scored")


def _weekend(full: dict, extra: dict) -> dict:
    """What Jolpica would answer for this race."""
    results = {d["code"]: {"name": d["name"], "team": d["team"], "grid": d["grid"], "position": d["finish"],
                           "classified": d["classified"], "status": d["status"]} for d in full["drivers"]}
    return {"results": results, "quali": extra["quali"], "sprint": extra["sprint"]}


@pytest.fixture(scope="module")
def trained():
    """The model as it was before the first of the two races: trained on nothing that came later."""
    from src.data.history import load_history

    history = load_history(list(range(2021, 2027)))
    return fit_pair(history[history["Date"] < pd.Timestamp("2026-06-28")])


@pytest.mark.parametrize(("slug", "event"), RACES)
def test_published_race_follows_from_its_laps(race_cache, slug, event):
    from src.data.races import load_race

    full, extra = published(slug), published(slug, ".detail")
    new, new_extra, summary = export_race(load_race(2026, event), load_multiclass(), {k: full[k] for k in META}, _weekend(full, extra), {})
    # The predictions come from another model here; everything else has to be the same to the last digit.
    said = ("chance", "mix", "why")
    assert [{k: v for k, v in d.items() if k not in said} for d in new["drivers"]] == \
           [{k: v for k, v in d.items() if k not in said} for d in full["drivers"]]
    assert json.loads(json.dumps(new_extra)) == extra
    for key in ("laps", "winner", "winnerPlan", "stops", "perCar", "neutral", "scoredStops", "sc", "vsc"):
        assert new[key] == full[key], key
    assert summary["flagged"] <= summary["scoredStops"]


def test_published_predictions_follow_from_the_races_before(race_cache, trained):
    from src.data.races import load_race

    slug, event = RACES[0]
    full, extra = published(slug), published(slug, ".detail")
    new, _, _ = export_race(load_race(2026, event), trained, {k: full[k] for k in META}, _weekend(full, extra), {})
    for mine, theirs in zip(new["drivers"], full["drivers"]):
        assert [c is None for c in mine["chance"]] == [c is None for c in theirs["chance"]]
        gap = [abs(a - b) for a, b in zip(mine["chance"], theirs["chance"]) if a is not None]
        assert max(gap, default=0) <= 2, mine["code"]  # another processor may round the last digit differently


@pytest.mark.parametrize("slug", [slug for slug, _ in RACES] + ["2021-monaco", "2022-austrian"])
def test_every_list_covers_every_lap(slug):
    full, extra = published(slug), published(slug, ".detail")
    assert full["reasons"] == list(REASONS)
    for car, more in zip(full["drivers"], extra["drivers"], strict=True):
        n = len(car["lap"])
        assert {len(car[k]) for k in ("pos", "gap", "tyre", "age", "chance", "mix", "drop", "behind", "why")} == {n}, car["code"]
        assert {len(more[k]) for k in ("time", "clean", "clock", "wear")} == {n}, car["code"]
        assert sum(laps for _, laps in car["plan"]) == n
        assert set(car["stops"]) <= set(car["lap"])
        assert all(c is None or 0 <= c <= 100 for c in car["chance"])
        assert full["scored"] or not any(car["why"])


def test_index_and_season_results_agree_with_the_races():
    index = json.loads((SITE_DATA / "races.json").read_text(encoding="utf-8"))
    model = json.loads((SITE_DATA / "model.json").read_text(encoding="utf-8"))
    assert len({r["slug"] for r in index}) == len(index)
    for one in model["seasons"]:
        for part, wet in ((one, False), (one["wet"], True)):
            races = [r for r in index if r["year"] == one["year"] and r["scored"] and r["wet"] == wet]
            if part:
                assert (part["stops_flagged"], part["stops"]) == (sum(r["flagged"] for r in races), sum(r["scoredStops"] for r in races))


@pytest.fixture
def one_season(race_cache, tmp_path, monkeypatch):
    """A season of two races, written to an empty folder with a model that only remembers what it was given."""
    seen = []
    model = load_multiclass()
    events = pd.DataFrame({"EventName": [e for _, e in RACES], "RoundNumber": [8, 16],
                           "EventDate": pd.to_datetime([published(s)["date"] for s, _ in RACES])})
    weekends = {}
    for (slug, _), n in zip(RACES, (8, 16)):
        full = published(slug)
        venue = {"place": full["place"], "country": full["country"], "circuit": full["circuit"], "circuit_name": full["track"]}
        weekends[n] = {**_weekend(full, published(slug, ".detail")), "venue": venue}
    monkeypatch.setattr(season.fastf1, "get_event_schedule", lambda *_, **__: events)
    monkeypatch.setattr(season, "weekend_facts", lambda year: weekends)
    monkeypatch.setattr(season, "fit_pair", lambda laps: seen.append(laps) or model)
    monkeypatch.setattr(season.overtakes, "load", lambda *_: None)
    monkeypatch.setattr(season.pit_times, "remember", lambda *_: None)
    monkeypatch.setattr(season, "build_season", lambda year: {"rounds": [{"round": 8}, {"round": 16}], "drivers": [], "teams": []})
    monkeypatch.setattr(files, "FOLDER", str(tmp_path / "site"))
    return SimpleNamespace(seen=seen, events=events, folder=tmp_path / "site")


def test_every_race_is_predicted_from_earlier_races_only(one_season):
    site = season.SiteExport(2026)
    site.season(2026)
    site.finish()
    assert len(one_season.seen) == 2
    for given, day in zip(one_season.seen, one_season.events["EventDate"]):
        assert given["Date"].max() < day
        assert given["Year"].min() == 2021
    read = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in one_season.folder.rglob("*.json")}
    assert [r["slug"] for r in read["races.json"]] == ["2026-bahrain", "2026-austrian"]  # latest first
    assert read["model.json"]["seasons"][0]["races"] == 1 and read["model.json"]["seasons"][0]["wet"]["races"] == 1
    assert sum(share for _, share in read["model.json"]["reasons"]) == pytest.approx(100, abs=5)
    assert [r["slug"] for r in read["2026.json"]["rounds"]] == ["2026-austrian", "2026-bahrain"]


def _written(folder) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in folder.rglob("*.json")}


def _run(**kwargs) -> None:
    site = season.SiteExport(2026)
    site.season(2026, **kwargs)
    site.finish()


def test_races_on_the_site_are_left_alone(one_season, monkeypatch):
    """The weekly update starts without the old laps, and some of them can no longer be downloaded completely."""
    _run()
    before = _written(one_season.folder)
    monkeypatch.setattr(season, "load_race", lambda *_: pytest.fail("an old race was loaded again"))
    _run()
    assert _written(one_season.folder) == before


def test_a_poorer_download_never_replaces_a_race(one_season, monkeypatch):
    _run()
    before = _written(one_season.folder)
    load = season.load_race

    def second_source(year, event):
        race = load(year, event)
        return replace(race, source="live", features=race.features[race.features["Driver"] != "VER"])

    monkeypatch.setattr(season, "load_race", second_source)
    _run(rebuild=True)
    assert _written(one_season.folder) == before


def test_a_new_race_that_does_not_load_is_added_later(one_season, monkeypatch):
    load = season.load_race

    def feed(year, event):
        if event == "Bahrain Grand Prix":
            raise ConnectionError("feed is down")
        return load(year, event)

    monkeypatch.setattr(season, "load_race", feed)
    _run()
    assert set(season.SiteExport(2026).index) == {"2026-austrian"}
    monkeypatch.setattr(season, "load_race", load)
    _run()
    assert set(season.SiteExport(2026).index) == {"2026-austrian", "2026-bahrain"}


@pytest.mark.parametrize(("event", "slug"), [("São Paulo Grand Prix", "2026-sao-paulo"), ("70th Anniversary Grand Prix", "2026-70th-anniversary")])
def test_addresses_are_plain_letters(event, slug):
    assert files.slugify(2026, event) == slug


def test_nothing_is_written_that_browsers_cannot_read(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "FOLDER", str(tmp_path))
    with pytest.raises(ValueError, match="JSON"):
        files.write("x.json", {"gap": np.nan})
