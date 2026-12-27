"""A whole season for the website: every race predicted by a model that had only seen the races before it."""

from __future__ import annotations

import logging

import fastf1
import numpy as np
import pandas as pd

from src.config import PIT_BOX_THRESHOLD, PIT_DECISION_THRESHOLD, PIT_WINDOW, TRAIN_YEARS
from src.data import jolpica, overtakes, pit_times
from src.data.history import load_history
from src.data.processor import modelling_rows, prepare_X_y
from src.data.races import RaceFrames, load_race
from src.data.season import build_season
from src.export import files
from src.export.race import NO_TEAM_COLOR, REASONS, by_reason, export_race
from src.models.pitstop import StrategyModel, fit_pair, score_laps

log = logging.getLogger("export")
FIRST_YEAR = min(TRAIN_YEARS)
TRACK_KEYS = ("version", "length", "track", "rotation", "corners", "passes", "skipped", "covered")


def weekend_facts(year: int) -> dict[int, dict]:
    """Official results, qualifying and venue per round."""
    rows, quali = jolpica.race_results(year), jolpica.qualifying(year)
    keep = ("code", "name", "team", "grid", "position", "classified", "points")
    out = {}
    for venue in jolpica.schedule(year):
        mine = [r for r in rows if r["round"] == venue["round"]]
        out[venue["round"]] = {
            "venue": venue,
            "results": {r["code"]: r for r in mine if r["session"] == "Race"},
            "sprint": [{k: r[k] for k in keep} for r in mine if r["session"] == "Sprint"],
            "quali": quali.get(venue["round"], []),
        }
    return out


def export_track(slug: str, year: int, event: str, date: pd.Timestamp) -> None:
    """Track map and overtakes. A race stays on the site without them when the positions are missing."""
    name = f"races/{slug}.track.json"
    if files.read(name, {}).get("version") == overtakes.VERSION:
        return
    try:
        data = overtakes.load(year, event, date)
    except Exception as exc:
        log.warning("  no track for %s: %s", event, type(exc).__name__)
        return
    if data:
        files.write(name, {k: data[k] for k in TRACK_KEYS if k in data})


def reason_shares(laps: pd.DataFrame, model: StrategyModel) -> list[list]:
    """How much each group of facts moves the pit chance on average, as shares of 100."""
    X, _, _ = prepare_X_y(laps.sample(min(len(laps), 6000), random_state=0))
    size = np.abs(by_reason(model, X)).mean(axis=0, dtype=float)
    total = size.sum()
    return sorted(([name, round(100 * float(v) / float(total))] for name, v in zip(REASONS, size)), key=lambda r: -r[1])


class SiteExport:
    """Keeps the index and the test results together while the seasons are written one by one."""

    def __init__(self, last_year: int) -> None:
        self.history = load_history(list(range(FIRST_YEAR, last_year + 1)))
        self.index = {r["slug"]: r for r in files.read("races.json", [])}
        known = files.read("model.json", {})
        self.results = {s["year"]: s for s in known.get("seasons", [])}
        self.reasons = known.get("reasons", [])

    def season(self, year: int) -> None:
        weekends, colors = weekend_facts(year), {}
        predicted, model, incomplete = [], None, False
        for event in fastf1.get_event_schedule(year, include_testing=False).itertuples():
            if event.EventDate > pd.Timestamp.now():
                break
            try:
                race = load_race(year, event.EventName)
            except Exception as exc:
                log.warning("  skip %s: %s", event.EventName, type(exc).__name__)
                incomplete = incomplete or files.slugify(year, event.EventName) in self.index
                continue
            weekend = weekends[int(event.RoundNumber)]
            if not weekend["results"]:
                log.warning("  skip %s: no official result yet", event.EventName)
                continue
            laps, used = self.race(year, event, race, weekend, colors)
            if used is not None:
                predicted.append(laps)
                model = used
        if incomplete:
            log.warning("A race already on the site did not load; keeping the old %d test results", year)
        elif predicted:
            self._score(year, pd.concat(predicted, ignore_index=True), model)
        self._standings(year, colors)

    def race(self, year: int, event, race: RaceFrames, weekend: dict, colors: dict) -> tuple[pd.DataFrame | None, StrategyModel | None]:
        """Write the files of one race. Returns its scored laps and the model that predicted them."""
        meta = self._meta(year, event, race.all_laps, weekend["venue"])
        model = fit_pair(self.history[self.history["Date"] < event.EventDate]) if meta["scored"] else None
        full, extra, summary = export_race(race, model, meta, weekend, colors)
        slug = meta["slug"]
        files.write(f"races/{slug}.json", full)
        files.write(f"races/{slug}.detail.json", extra)
        export_track(slug, year, event.EventName, event.EventDate)
        self.index[slug] = summary
        if model is None:
            log.info("  %s: no predictions", slug)
            return None, None
        log.info("  %s: %s of %s stops flagged", slug, summary["flagged"], summary["scoredStops"])
        rows = modelling_rows(race.features)
        return rows.assign(Chance=model.pit.predict_proba(prepare_X_y(rows)[0])[:, 1], Wet=meta["wet"]), model

    @staticmethod
    def _meta(year: int, event, laps: pd.DataFrame, venue: dict) -> dict:
        tyre_data = bool(laps["TyreDataOk"].iloc[0])
        pit_times.remember(year, event.EventName, venue["circuit"], laps)
        return {
            "slug": files.slugify(year, event.EventName), "year": year, "round": int(event.RoundNumber),
            "event": event.EventName, "place": venue["place"], "country": venue["country"],
            "circuit": venue["circuit"], "track": venue["circuit_name"],
            "date": event.EventDate.strftime("%Y-%m-%d"), "wet": bool(laps["WetRace"].iloc[0]),
            "tyreData": tyre_data,
            "pitTime": pit_times.typical(year, event.EventName),
            # Without tyre data there is nothing to go on, and before the first season nothing to learn from.
            "scored": tyre_data and year > FIRST_YEAR,
        }

    def _score(self, year: int, laps: pd.DataFrame, model: StrategyModel) -> None:
        """How the season went, dry and wet races apart, and what the last model looked at."""
        def result(part: pd.DataFrame) -> dict:
            return score_laps(part, part["Chance"].to_numpy(), PIT_DECISION_THRESHOLD)

        wet = laps["Wet"].to_numpy(bool)
        self.results[year] = {"year": year, **result(laps[~wet]), "wet": result(laps[wet]) if wet.any() else None}
        if year == max(self.results):
            self.reasons = reason_shares(laps, model)

    def _standings(self, year: int, colors: dict[str, str]) -> None:
        season = build_season(year)
        if not season["rounds"]:
            log.info("  no races in %d yet", year)
            return
        slugs = {r["round"]: slug for slug, r in self.index.items() if r["year"] == year}
        for row in season["drivers"]:
            row["color"] = colors.get(row["team"], NO_TEAM_COLOR)
        for row in season["teams"]:
            row["color"] = colors.get(row["name"], NO_TEAM_COLOR)
        for row in season["rounds"]:
            row["slug"] = slugs.get(row["round"])
        files.write(f"seasons/{year}.json", season)

    def finish(self) -> None:
        files.write("races.json", sorted(self.index.values(), key=lambda r: r["date"], reverse=True))
        files.write("model.json", {
            "threshold": PIT_DECISION_THRESHOLD, "box": PIT_BOX_THRESHOLD, "window": PIT_WINDOW, "reasons": self.reasons,
            "seasons": [self.results[y] for y in sorted(self.results)],
        })
        log.info("Site data written to %s", files.FOLDER)
