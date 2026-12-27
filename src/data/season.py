"""One season as the website shows it: standings, results and teammate battles."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from src.data import jolpica

MIN_SHARED_RACES = 3


def _order(rows: dict[str, dict]) -> list[str]:
    """Championship order: points, then most wins, then most seconds, and so on."""
    return sorted(rows, key=lambda k: (-rows[k]["points"], [-n for n in rows[k]["places"]]))


def _tally(results: list[dict], key: str) -> dict[str, dict]:
    rows: dict[str, dict] = defaultdict(lambda: {"points": 0.0, "places": [0] * 30})
    for r in results:
        rows[r[key]]["points"] += r["points"]
        if r["session"] == "Race":
            rows[r[key]]["places"][r["position"] - 1] += 1
    return rows


def _driver(code: str, results: list[dict], quali: dict[int, list[dict]], done: list[int], points: float) -> dict:
    """One line of the drivers' table. `done` holds the rounds that were run, in order."""
    at = {n: i for i, n in enumerate(done)}
    mine = [r for r in results if r["code"] == code]
    races = [r for r in mine if r["session"] == "Race"]
    classified = [r for r in races if r["classified"].isdigit()]
    weekend, finishes = [0.0] * len(done), [None] * len(done)
    for r in mine:
        weekend[at[r["round"]]] += r["points"]
    for r in races:
        finishes[at[r["round"]]] = r["position"] if r["classified"].isdigit() else r["classified"]
    return {
        "code": code, "name": mine[-1]["name"], "team": (races or mine)[-1]["team"],
        "points": points, "perRace": weekend, "finishes": finishes,
        "wins": sum(r["position"] == 1 for r in classified),
        "podiums": sum(r["position"] <= 3 for r in classified),
        "scored": sum(r["points"] > 0 for r in races),
        "poles": sum(any(q["code"] == code and q["position"] == 1 for q in rows) for rows in quali.values()),
        "fastest": sum(r["fastest_lap"] for r in races),
        "retired": sum(r["classified"] == "R" for r in races),
        "races": len(races),
        "avgFinish": _mean([r["position"] for r in classified]),
        "avgGrid": _mean([r["grid"] for r in races if r["grid"] > 0]),
        "gained": sum(r["grid"] - r["position"] for r in classified if r["grid"] > 0),
    }


def build_season(year: int) -> dict:
    results, quali, schedule = jolpica.race_results(year), jolpica.qualifying(year), jolpica.schedule(year)
    done = sorted({r["round"] for r in results if r["session"] == "Race"})
    sprints = {r["round"] for r in results if r["session"] == "Sprint"}
    tally, teams = _tally(results, "code"), _tally(results, "team")
    return {
        "year": year,
        "complete": len(done) == len(schedule),
        "rounds": [{"round": r["round"], "name": r["name"], "date": r["date"], "sprint": r["round"] in sprints}
                   for r in schedule if r["round"] in done],
        "drivers": [_driver(code, results, quali, done, tally[code]["points"]) for code in _order(tally)],
        "teams": [{
            "name": t, "points": teams[t]["points"], "wins": teams[t]["places"][0],
            "podiums": sum(teams[t]["places"][:3]),
            "drivers": sorted({r["code"] for r in results if r["team"] == t}, key=lambda c: (-tally[c]["points"], c)),
        } for t in _order(teams)],
        "duels": _duels(results, quali),
    }


def _mean(values: list[int]) -> float | None:
    return round(sum(values) / len(values), 1) if values else None


def _duel(team: str, a: str, b: str, shared: list[int], rounds: dict, grid: dict, points: dict) -> dict:
    """Two teammates over the weekends they shared; the better one comes first."""
    race, sat, pts = [0, 0], [0, 0], [0.0, 0.0]
    for rnd in shared:
        ra, rb = rounds[rnd][a], rounds[rnd][b]
        if ra["classified"].isdigit() and rb["classified"].isdigit():
            race[ra["position"] > rb["position"]] += 1
        if (rnd, a) in grid and (rnd, b) in grid:
            sat[grid[rnd, a] > grid[rnd, b]] += 1
        pts[0] += points[rnd, a]
        pts[1] += points[rnd, b]
    duel = {"team": team, "drivers": [a, b], "shared": len(shared), "race": race, "quali": sat, "points": pts}
    if (pts[1], race[1]) > (pts[0], race[0]):
        duel.update({k: duel[k][::-1] for k in ("drivers", "race", "quali", "points")})
    return duel


def _duels(results: list[dict], quali: dict[int, list[dict]]) -> list[dict]:
    """Teammates compared only over the weekends they shared a team."""
    grid = {(rnd, q["code"]): q["position"] for rnd, rows in quali.items() for q in rows}
    by_team: dict[str, dict[int, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    points: dict[tuple[int, str], float] = defaultdict(float)
    for r in results:
        points[r["round"], r["code"]] += r["points"]
        if r["session"] == "Race":
            by_team[r["team"]][r["round"]][r["code"]] = r
    out = []
    for team, rounds in by_team.items():
        pairs = defaultdict(list)
        for rnd, cars in rounds.items():
            for a, b in combinations(sorted(cars), 2):
                pairs[a, b].append(rnd)
        out += [_duel(team, a, b, shared, rounds, grid, points) for (a, b), shared in pairs.items() if len(shared) >= MIN_SHARED_RACES]
    return sorted(out, key=lambda d: -sum(d["points"]))
