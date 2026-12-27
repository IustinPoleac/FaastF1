"""Export races and predictions as static JSON for the public website.

    python scripts/export_site.py --years 2021 2022 2023 2024 2025 2026   # everything
    python scripts/export_site.py --years 2026                            # after a race weekend

Honesty rule: every race is predicted by a model trained only on the races run
before it, wet ones included. So the model is retrained before each race, the
way it would have been at the time. The first season has nothing earlier to
learn from and gets no predictions.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import fastf1  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import PIT_BOX_THRESHOLD, PIT_DECISION_THRESHOLD, PIT_WINDOW, TRAIN_YEARS  # noqa: E402
from src.data import jolpica, overtakes, pit_times  # noqa: E402
from src.data.analysis import rejoin_behind, stop_battles, tyre_wear  # noqa: E402
from src.data.fetcher import init_cache  # noqa: E402
from src.data.history import load_history, update_history  # noqa: E402
from src.data.processor import get_feature_columns, modelling_rows, prepare_X_y  # noqa: E402
from src.data.races import RaceFrames, load_race  # noqa: E402
from src.data.season import build_season  # noqa: E402
from src.models.pitstop import (  # noqa: E402
    StrategyModel, fit_pair, get_shap_values, score_laps, stop_recall,
)

log = logging.getLogger("export")
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "web", "public", "data"))
FIRST_YEAR = min(TRAIN_YEARS)
TRACK_KEYS = ("version", "length", "track", "rotation", "corners", "passes", "skipped", "covered")

# Features that say the same thing to a reader are explained as one reason.
REASONS: dict[str, list[str]] = {
    "tyre age": ["TyreAge", "AgeVsField", "AgeRankCompound"],
    "tyre compound": ["Compound_SOFT", "Compound_MEDIUM", "Compound_HARD", "Compound_INTERMEDIATE", "Compound_WET", "SameCompoundShare"],
    "pace loss": ["LapTimeDelta", "DegRate", "KF_DegRate", "KF_Residual", "KF_DegCliff", "PaceNorm", "PaceNormChange", "OwnTrend"],
    "laps left": ["LapNumber", "LapsRemaining", "RaceProgress"],
    "stops made so far": ["StopsMade", "StintPosition", "StopsVsField", "MoreStopsShare"],
    "the two-compound rule": ["NeedsCompoundChange"],
    "when others gave up this tyre": ["ExpectedAge", "StopAgeGap", "StopsOffCompound"],
    "rivals stopping": ["FieldPitsLast3", "PitShareLastLap", "AheadAge", "AheadStops", "AheadJustPitted", "BehindAge", "BehindStops",
                        "BehindJustPitted", "ThreatBehind", "TeammateAge", "TeamJustPitted", "TeamStopsDiff"],
    "traffic around the car": ["GapAhead", "GapAheadChange", "GapBehind", "PositionsLostIfPit", "RejoinGap", "UndercutOpportunity"],
    "safety car": ["SafetyCar", "VSC", "NeutralLaps", "SinceNeutral", "NeutralPitShare"],
    "changing weather": ["WetShare", "WetShareChange3", "SameTypeShare", "OtherTypeGain", "FieldSlow", "FieldTrend3"],
    "track position": ["Position", "PositionChange3"],
    "track temperature": ["TrackTemp"],
}
MAX_GAP_S = 180  # seconds; anything larger is a car that sat in the garage
NEAR_S = 10  # a car further ahead than this does not hold you up after a stop
COMPOUND_CODE = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}


def slugify(year: int, event: str) -> str:
    text = unicodedata.normalize("NFKD", event).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\bgrand prix\b", "", text)
    return f"{year}-" + re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def _num(value, digits: int | None = None):
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits) if digits else int(round(float(value)))


def _stint_plan(d: pd.DataFrame) -> list[list]:
    """[[compound, laps], ...] in the order used, changes under a red flag included."""
    changed = (d["Compound"] != d["Compound"].shift()) | (d["TyreAge"].diff() <= 0)
    fitted = changed.cumsum()
    return [[COMPOUND_CODE.get(g["Compound"].iloc[-1], "?"), int(len(g))] for _, g in d.groupby(fitted)]


def export_race(race: RaceFrames, model: StrategyModel | None, meta: dict, weekend: dict, colors: dict) -> tuple[dict, dict, dict]:
    """(replay file, detail file for the charts below it, one-line summary for the index)."""
    laps = race.features.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    cols = get_feature_columns()
    scored = pd.Series(False, index=laps.index)
    chance, mix, shap = np.zeros(len(laps)), np.zeros((len(laps), 3)), np.zeros((len(laps), len(cols)))
    if meta["scored"]:
        scored.loc[modelling_rows(laps).index] = True
        X, _, _ = prepare_X_y(laps)
        chance, mix = model.pit.predict_proba(X)[:, 1], model.compound.predict_proba(X)
        shap = get_shap_values(model.pit, X)
    grouped = np.column_stack([shap[:, [cols.index(c) for c in group]].sum(axis=1) for group in REASONS.values()])

    raw = race.all_laps.join(rejoin_behind(race.all_laps, meta["pitTime"]))
    raw = raw.merge(race.kf[["Driver", "LapNumber", "KF_DegRate"]], on=["Driver", "LapNumber"], how="left")
    raw = laps[["Driver", "LapNumber"]].merge(raw, on=["Driver", "LapNumber"], how="left")
    start = raw["LapStartTimeSeconds"].min()

    official = weekend["results"]
    paint = race.results.set_index("Driver")["TeamColor"].to_dict() if not race.results.empty else {}
    order = sorted(laps["Driver"].unique(), key=lambda c: official[c]["position"] if c in official else 99)
    place = {code: i for i, code in enumerate(order)}
    drivers, detail = [], []
    for code in order:
        d = laps[laps["Driver"] == code]
        idx = d.index.to_numpy()
        ok = scored.loc[idx].to_numpy()
        info = official.get(code, {})
        team = info.get("team") or str(d["Team"].dropna().iloc[-1])
        color = str(paint.get(code) or "")
        if re.fullmatch(r"[0-9A-Fa-f]{6}", color):
            colors.setdefault(team, f"#{color.lower()}")
        why = []
        for row, use in zip(grouped[idx], ok):
            top = np.argsort(-np.abs(row))[:3]
            why.append([[int(g), int(round(row[g] * 10))] for g in top] if use else None)
        more = raw.loc[idx]
        plan = _stint_plan(d)
        drivers.append({
            "code": code,
            "name": info.get("name", code),
            "team": team,
            "color": colors.get(team, "#8a939b"),
            "grid": info.get("grid"),
            "finish": info.get("position"),
            "classified": info.get("classified", ""),
            "status": info.get("status", ""),
            "lap": d["LapNumber"].astype(int).tolist(),
            "pos": [_num(v) for v in d["Position"]],
            # A car many laps down has no meaningful gap to the one "ahead".
            "gap": [_num(v, 1) if v < MAX_GAP_S else None for v in d["GapAhead"].where(d["Position"] != 1)],
            "tyre": "".join(d["Compound"].map(COMPOUND_CODE).fillna("?")),
            "age": d["TyreAge"].astype(int).tolist(),
            "chance": [_num(p * 100) if use else None for p, use in zip(chance[idx], ok)],
            "mix": [[_num(v * 100) for v in m] if use and not meta["wet"] else None for m, use in zip(mix[idx], ok)],
            "drop": [_num(v) for v in more["RejoinPlaces"]],
            "behind": [[place[c], _num(g, 1)] if isinstance(c, str) and g < NEAR_S else None
                       for c, g in zip(more["RejoinBehind"], more["RejoinGap"])],
            "why": why,
            "stops": d.loc[d["PitStop"] == 1, "LapNumber"].astype(int).tolist(),
            "plan": plan,
        })
        detail.append({
            "code": code,
            "time": [_num(v, 3) for v in more["LapTimeSeconds"]],
            "clean": "".join("1" if v else "0" for v in more["IsAccurate"].fillna(False).astype(bool)),
            "clock": [_num(v - start, 1) for v in more["TimeSeconds"]],
            "wear": [_num(v * 1000) for v in more["KF_DegRate"]],
        })

    flags = race.all_laps.groupby("LapNumber")[["SafetyCar", "VSC"]].max()
    flagged = stops = boxed = None
    if meta["scored"]:
        rows = modelling_rows(laps)
        flagged, stops = stop_recall(rows, chance[rows.index], PIT_DECISION_THRESHOLD)
        boxed, _ = stop_recall(rows, chance[rows.index], PIT_BOX_THRESHOLD)
    finished = [d for d in drivers if d["classified"].isdigit()]
    temps = race.all_laps["TrackTemp"].dropna().astype(float)
    best = race.pace_laps.dropna(subset=["LapTimeSeconds"]).nsmallest(1, "LapTimeSeconds")
    summary = {
        **meta,
        "laps": int(race.all_laps["LapNumber"].max()),  # run, not planned: rain cut some races short
        "winner": drivers[0]["name"] if drivers and drivers[0]["finish"] == 1 else None,
        "winnerPlan": drivers[0]["plan"] if drivers and meta["tyreData"] else None,
        "stops": int(race.all_laps["PitStop"].sum()),
        "perCar": round(float(np.mean([len(d["stops"]) for d in finished])), 1) if finished else None,
        "neutral": int((flags.max(axis=1) == 1).sum()),
        "flagged": flagged,
        "boxed": boxed,
        "scoredStops": stops,
    }
    full = {
        **summary,
        "sc": flags.index[flags["SafetyCar"] == 1].astype(int).tolist(),
        "vsc": flags.index[flags["VSC"] == 1].astype(int).tolist(),
        "reasons": list(REASONS),
        "drivers": drivers,
    }
    usable = meta["tyreData"] and not meta["wet"]
    extra = {
        "temp": [_num(temps.min()), _num(temps.max())] if len(temps) else None,
        "best": {"code": best["Driver"].iloc[0], "lap": int(best["LapNumber"].iloc[0]), "time": _num(best["LapTimeSeconds"].iloc[0], 3)} if len(best) else None,
        "wear": tyre_wear(race.all_laps) if usable else {},
        "battles": stop_battles(race.all_laps) if usable else [],
        "quali": weekend["quali"],
        "sprint": weekend["sprint"],
        "drivers": detail,
    }
    return full, extra, summary


def weekend_facts(year: int) -> dict[int, dict]:
    """Official results, qualifying and venue per round."""
    rows = jolpica.race_results(year)
    quali = jolpica.qualifying(year)
    out = {}
    for venue in jolpica.schedule(year):
        n = venue["round"]
        mine = [r for r in rows if r["round"] == n]
        keep = ("code", "name", "team", "grid", "position", "classified", "points")
        out[n] = {
            "venue": venue,
            "results": {r["code"]: r for r in mine if r["session"] == "Race"},
            "sprint": [{k: r[k] for k in keep} for r in mine if r["session"] == "Sprint"],
            "quali": quali.get(n, []),
        }
    return out


def reason_shares(laps: pd.DataFrame, model: StrategyModel) -> list[list]:
    """How much each group of facts moves the pit chance on average, as shares of 100."""
    X, _, _ = prepare_X_y(laps.sample(min(len(laps), 6000), random_state=0))
    shap, cols = get_shap_values(model.pit, X), get_feature_columns()
    size = {name: float(np.abs(shap[:, [cols.index(c) for c in g]].sum(axis=1)).mean()) for name, g in REASONS.items()}
    total = sum(size.values())
    return sorted(([k, round(100 * v / total)] for k, v in size.items()), key=lambda r: -r[1])


def _write(name: str, data) -> None:
    os.makedirs(os.path.dirname(os.path.join(OUT, name)), exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _read(name: str, default):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def export_track(slug: str, year: int, event: str, date: pd.Timestamp) -> None:
    """Track map and overtakes. A race stays on the site without them when the positions are missing."""
    name = f"races/{slug}.track.json"
    if _read(name, {}).get("version") == overtakes.VERSION:
        return
    try:
        data = overtakes.load(year, event, date)
    except Exception as exc:
        log.warning("  no track for %s: %s", event, type(exc).__name__)
        return
    if data:
        _write(name, {k: data[k] for k in TRACK_KEYS if k in data})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", nargs="+", type=int, required=True)
    args = parser.parse_args()
    if min(args.years) < FIRST_YEAR:
        parser.error(f"the lap data starts in {FIRST_YEAR}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fastf1").setLevel(logging.ERROR)
    init_cache()

    update_history(args.years)
    history = load_history(list(range(FIRST_YEAR, max(args.years) + 1)))
    index = {r["slug"]: r for r in _read("races.json", [])}
    known = _read("model.json", {})
    seasons = {s["year"]: s for s in known.get("seasons", [])}
    shares = known.get("reasons", [])
    for year in args.years:
        done: list[pd.DataFrame] = []
        weekends, colors, incomplete = weekend_facts(year), {}, False
        for event in fastf1.get_event_schedule(year, include_testing=False).itertuples():
            if event.EventDate > pd.Timestamp.now():
                break
            try:
                race = load_race(year, event.EventName)
            except Exception as exc:
                log.warning("  skip %s: %s", event.EventName, type(exc).__name__)
                incomplete = incomplete or slugify(year, event.EventName) in index
                continue
            weekend = weekends[int(event.RoundNumber)]
            if not weekend["results"]:
                log.warning("  skip %s: no official result yet", event.EventName)
                continue
            venue = weekend["venue"]
            meta = {
                "slug": slugify(year, event.EventName), "year": year, "round": int(event.RoundNumber),
                "event": event.EventName, "place": venue["place"], "country": venue["country"],
                "circuit": venue["circuit"], "track": venue["circuit_name"],
                "date": event.EventDate.strftime("%Y-%m-%d"), "wet": bool(race.all_laps["WetRace"].iloc[0]),
                "tyreData": bool(race.all_laps["TyreDataOk"].iloc[0]),
            }
            pit_times.remember(year, event.EventName, meta["circuit"], race.all_laps)
            meta["pitTime"] = pit_times.typical(year, event.EventName)
            # Without tyre data there is nothing to go on, and before the first season nothing to learn from.
            meta["scored"] = meta["tyreData"] and year > FIRST_YEAR
            model = fit_pair(history[history["Date"] < event.EventDate]) if meta["scored"] else None
            full, extra, summary = export_race(race, model, meta, weekend, colors)
            _write(f"races/{meta['slug']}.json", full)
            _write(f"races/{meta['slug']}.detail.json", extra)
            export_track(meta["slug"], year, event.EventName, event.EventDate)
            index[meta["slug"]] = summary
            if meta["scored"]:
                rows = modelling_rows(race.features)
                done.append(rows.assign(Chance=model.pit.predict_proba(prepare_X_y(rows)[0])[:, 1], Wet=meta["wet"]))
            log.info("  %s: %s", meta["slug"], f"{summary['flagged']} of {summary['scoredStops']} stops flagged" if meta["scored"] else "no predictions")
        if incomplete:
            log.warning("A race already on the site did not load; keeping the old %d test results", year)
        elif done:
            laps = pd.concat(done, ignore_index=True)
            wet = laps["Wet"].to_numpy(bool)

            def result(part: pd.DataFrame) -> dict:
                return score_laps(part, part["Chance"].to_numpy(), PIT_DECISION_THRESHOLD)

            seasons[year] = {"year": year, **result(laps[~wet]), "wet": result(laps[wet]) if wet.any() else None}
            if year == max(seasons):
                shares = reason_shares(laps, model)

        season = build_season(year)
        if not season["rounds"]:
            log.info("  no races in %d yet", year)
            continue
        for row in season["drivers"]:
            row["color"] = colors.get(row["team"], "#8a939b")
        for row in season["teams"]:
            row["color"] = colors.get(row["name"], "#8a939b")
        slugs = {r["round"]: slug for slug, r in index.items() if r["year"] == year}
        for row in season["rounds"]:
            row["slug"] = slugs.get(row["round"])
        _write(f"seasons/{year}.json", season)

    _write("races.json", sorted(index.values(), key=lambda r: r["date"], reverse=True))
    _write("model.json", {
        "threshold": PIT_DECISION_THRESHOLD, "box": PIT_BOX_THRESHOLD, "window": PIT_WINDOW, "reasons": shares,
        "seasons": [seasons[y] for y in sorted(seasons)],
    })
    log.info("Site data written to %s", OUT)


if __name__ == "__main__":
    main()
