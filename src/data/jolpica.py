"""Season results, qualifying and circuits from Jolpica (the Ergast successor)."""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import date

import requests

from src.data.cache import DATA_DIR

log = logging.getLogger(__name__)

BASE_URL = "https://api.jolpi.ca/ergast/f1"
_PAGE = 100
_http = requests.Session()
_http.headers["User-Agent"] = "FaastF1 (student portfolio project)"


def _fetch(path: str, offset: int) -> dict:
    for attempt in range(6):
        time.sleep(0.35)
        try:
            res = _http.get(f"{BASE_URL}/{path}.json", params={"limit": _PAGE, "offset": offset}, timeout=30)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        if res.status_code == 429 or res.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        res.raise_for_status()
        return res.json()["MRData"]
    raise RuntimeError(f"Jolpica did not answer for {path}")


def _races(year: int, what: str, key: str) -> list[dict]:
    """All races of a season for one table, with paged rows joined back together."""
    path = os.path.join(DATA_DIR, "jolpica", f"{year}_{what or 'schedule'}.json")
    fresh = year < date.today().year or (
        os.path.exists(path) and time.time() - os.path.getmtime(path) < 43_200
    )
    if os.path.exists(path) and fresh:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    merged: dict[int, dict] = {}
    offset, total = 0, 1
    while offset < total:
        page = _fetch(f"{year}/{what}" if what else str(year), offset)
        total = int(page["total"])
        for race in page["RaceTable"]["Races"]:
            known = merged.setdefault(int(race["round"]), {**race, key: []} if key else race)
            if key:
                known[key] += race.get(key, [])
        offset += _PAGE
    races = [merged[r] for r in sorted(merged)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(races, fh)
    return races


def team_name(name: str, year: int) -> str:
    """The name people use: "Haas", not "Haas F1 Team"."""
    short = name.removesuffix(" F1 Team")
    return "Racing Bulls" if short == "RB" and year >= 2025 else short


def schedule(year: int) -> list[dict]:
    return [{
        "round": int(r["round"]), "name": r["raceName"], "date": r["date"],
        "circuit": r["Circuit"]["circuitId"], "circuit_name": r["Circuit"]["circuitName"],
        "place": r["Circuit"]["Location"]["locality"], "country": r["Circuit"]["Location"]["country"],
    } for r in _races(year, "", "")]


def driver_name(driver: dict) -> str:
    """First and last name, with the accents Jolpica leaves out."""
    name = f"{driver['givenName']} {driver['familyName']}"
    return {"Rafael Camara": "Rafael Câmara"}.get(name, name)


def race_results(year: int) -> list[dict]:
    """One row per driver per Grand Prix and per sprint."""
    out = []
    for what, key, session in (("results", "Results", "Race"), ("sprint", "SprintResults", "Sprint")):
        for race in _races(year, what, key):
            for r in race[key]:
                out.append({
                    "round": int(race["round"]), "session": session,
                    "code": r["Driver"].get("code") or r["Driver"]["familyName"][:3].upper(),
                    "name": driver_name(r["Driver"]),
                    "team": team_name(r["Constructor"]["name"], year), "grid": int(r.get("grid") or 0),
                    "position": int(r["position"]), "classified": r["positionText"],
                    "points": float(r["points"]), "status": r["status"],
                    "fastest_lap": (r.get("FastestLap") or {}).get("rank") == "1",
                })
    return out


def _seconds(text: str | None) -> float | None:
    if not text:
        return None
    minutes, _, rest = text.rpartition(":")
    return round(int(minutes or 0) * 60 + float(rest), 3)


def qualifying(year: int) -> dict[int, list[dict]]:
    """{round: [{code, name, team, position, q1, q2, q3} ...]} in seconds."""
    return {
        int(race["round"]): [{
            "code": q["Driver"].get("code"), "name": driver_name(q["Driver"]),
            "team": team_name(q["Constructor"]["name"], year), "position": int(q["position"]),
            "q1": _seconds(q.get("Q1")), "q2": _seconds(q.get("Q2")), "q3": _seconds(q.get("Q3")),
        } for q in race["QualifyingResults"]]
        for race in _races(year, "qualifying", "QualifyingResults")
    }
