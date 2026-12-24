"""Season standings analytics — loads Ergast results and computes derived metrics."""

from __future__ import annotations

import datetime
import logging
import os
import time

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PARQUET_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "parquet")


# ── Grid → expected points (historical cross-season median baseline) ──────────
# Derived from ~5 seasons of F1 results: median points scored from each grid slot.
_GRID_EXPECTED_POINTS: dict[int, float] = {
    1: 19.5, 2: 14.0, 3: 11.0, 4: 8.5, 5: 6.5,
    6: 5.0,  7: 4.0,  8: 3.0,  9: 2.0, 10: 1.0,
    11: 0.5, 12: 0.3, 13: 0.2, 14: 0.1, 15: 0.0,
}


def season_results_path(year: int) -> str:
    return os.path.join(PARQUET_DIR, f"season_{year}_results.parquet")


def load_season_results(year: int) -> pd.DataFrame:
    """Load season results from parquet cache; falls back to live Ergast fetch.

    Returns a DataFrame with one row per driver per race event (races + sprints).
    Columns: Year, Round, RaceName, RaceDate, SessionType, Driver, FullName,
             Constructor, Position, GridPosition, Points, Status, DNF,
             FastestLap, PositionsGained.
    """
    path = season_results_path(year)
    if os.path.exists(path) and not _is_stale(year, path):
        return _mark_dnf(pd.read_parquet(path))

    log.info("Season %s not cached — fetching from Ergast (this may take ~15s)...", year)
    try:
        from scripts.precache_season import fetch_season_results
        df = fetch_season_results(year, verbose=False)
        if not df.empty:
            os.makedirs(PARQUET_DIR, exist_ok=True)
            df.to_parquet(path, index=False, compression="snappy")
            log.info("Cached season %s results to %s", year, path)
        return _mark_dnf(df)
    except Exception as exc:
        log.warning("Ergast fetch failed for %s: %s", year, exc)
        return _mark_dnf(pd.read_parquet(path)) if os.path.exists(path) else pd.DataFrame()


def _is_stale(year: int, path: str) -> bool:
    """A finished season never changes; refresh the running one once a day."""
    today = datetime.date.today()
    return year >= today.year and time.time() - os.path.getmtime(path) > 86_400


def is_dnf(status: str) -> bool:
    """True when the car did not finish.

    Lapped cars DID finish. The results feed used to call them "+1 Lap" and
    now says "Lapped", which was being counted as a retirement.
    """
    status = str(status).strip()
    return not (status in ("Finished", "Lapped") or (status.startswith("+") and "Lap" in status))


def _mark_dnf(df: pd.DataFrame) -> pd.DataFrame:
    if "Status" in df.columns:
        df["DNF"] = df["Status"].map(is_dnf).astype(int)
    return df


def race_results_only(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to race (not sprint) results."""
    if "SessionType" not in df.columns:
        return df
    return df[df["SessionType"] == "Race"].copy()


def compute_cumulative_standings(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-driver per-round cumulative stats.

    Input: raw results (from load_season_results), sprints included. Sprint
    points are added to the Grand Prix of the same weekend.
    Output: sorted by Round, then CumulativePoints descending.

    Columns added:
        CumulativePoints, RollingAvg3, Wins, Podiums, PointsFinishes,
        TotalDNFs, TotalPositionsGained, ExpectedPoints, PointsDelta,
        SeasonPosition
    """
    if df.empty:
        return pd.DataFrame()

    weekend = df.groupby(["Driver", "Round"])["Points"].sum()
    df = race_results_only(df).sort_values(["Driver", "Round"]).copy()
    race_points = df["Points"].copy()
    df["Points"] = [weekend[k] for k in zip(df["Driver"], df["Round"])]

    # Cumulative points
    df["CumulativePoints"] = df.groupby("Driver")["Points"].cumsum()

    # Rolling 3-race form
    df["RollingAvg3"] = (
        df.groupby("Driver")["Points"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
        .round(2)
    )

    # Running counts — use transform so results stay aligned
    df["Wins"]           = df.groupby("Driver")["Position"].transform(lambda s: (s == 1).cumsum())
    df["Podiums"]        = df.groupby("Driver")["Position"].transform(lambda s: (s <= 3).cumsum())
    df["PointsFinishes"] = df.groupby("Driver")["Points"].transform(lambda s: (s > 0).cumsum())
    df["TotalDNFs"]      = df.groupby("Driver")["DNF"].transform("cumsum")
    df["TotalPositionsGained"] = df.groupby("Driver")["PositionsGained"].transform("cumsum")

    # Expected points from grid position
    df["ExpectedPoints"] = df["GridPosition"].map(_GRID_EXPECTED_POINTS).fillna(0.0)
    df["PointsDelta"]    = (race_points - df["ExpectedPoints"]).round(2)

    # Season position after each round
    df["SeasonPosition"] = (
        df.groupby("Round")["CumulativePoints"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    return df.sort_values(["Round", "CumulativePoints"], ascending=[True, False])


def compute_final_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-driver season summary with all aggregate metrics.

    Pass ALL sessions: championship points include sprints. Every other
    statistic (wins, podiums, average finish) counts Grands Prix only.

    Includes: TotalPoints, Wins, Podiums, PointsFinishes, DNFs,
              FastestLaps, RacesEntered, AvgFinish, AvgGrid,
              AvgPositionsGained, ConsistencyScore (0–1, higher = more consistent),
              PointsDelta (vs grid-based expectation), FinalPosition.
    """
    if df.empty:
        return pd.DataFrame()

    all_points = df.groupby("Driver")["Points"].sum()
    # One row per driver even after a mid-season move; show the latest team.
    latest_team = df.sort_values("Round").groupby("Driver")["Constructor"].last()
    df = race_results_only(df).copy()
    df["_ExpectedPts"] = df["GridPosition"].map(_GRID_EXPECTED_POINTS).fillna(0.0)
    df["_PointsDelta"] = (df["Points"] - df["_ExpectedPts"]).round(2)

    grp = df.groupby(["Driver", "FullName"])
    summary = grp.agg(
        TotalPoints         = ("Points", "sum"),
        Wins                = ("Position", lambda x: (x == 1).sum()),
        Podiums             = ("Position", lambda x: (x <= 3).sum()),
        PointsFinishes      = ("Points", lambda x: (x > 0).sum()),
        DNFs                = ("DNF", "sum"),
        FastestLaps         = ("FastestLap", "sum"),
        RacesEntered        = ("Round", "count"),
        AvgFinish           = ("Position", "mean"),
        AvgGrid             = ("GridPosition", "mean"),
        AvgPositionsGained  = ("PositionsGained", "mean"),
        PointsDelta         = ("_PointsDelta", "sum"),
    ).reset_index()

    summary["TotalPoints"] = summary["Driver"].map(all_points)
    summary.insert(2, "Constructor", summary["Driver"].map(latest_team))

    # Consistency: lower std of finish positions = more consistent
    pos_std = df.groupby("Driver")["Position"].std().fillna(0).rename("_pos_std")
    summary = summary.merge(pos_std, on="Driver", how="left")
    summary["ConsistencyScore"] = (1.0 - summary["_pos_std"] / 19.0).clip(0, 1).round(3)
    summary = summary.drop(columns=["_pos_std"])

    # Final championship position; ties are split by wins, then podiums
    summary = summary.sort_values(["TotalPoints", "Wins", "Podiums"], ascending=False).reset_index(drop=True)
    summary.insert(0, "FinalPosition", summary.index + 1)

    return summary


def compute_teammate_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Per-round teammate head-to-head: which driver in each constructor pair won?

    Returns one row per constructor per round with columns:
        Round, RaceName, Constructor, Driver1, Driver2,
        Points1, Points2, Winner (driver code or 'tie')
    """
    if df.empty or "Constructor" not in df.columns:
        return pd.DataFrame()

    rows = []
    for (rnd, ctor), grp in df.groupby(["Round", "Constructor"]):
        drivers = grp[["Driver", "Points"]].sort_values("Driver").reset_index(drop=True)
        if len(drivers) < 2:
            continue
        d1, p1 = drivers.iloc[0]["Driver"], float(drivers.iloc[0]["Points"])
        d2, p2 = drivers.iloc[1]["Driver"], float(drivers.iloc[1]["Points"])
        winner = d1 if p1 > p2 else (d2 if p2 > p1 else "tie")
        race_name = grp["RaceName"].iloc[0]
        rows.append({
            "Round": rnd, "RaceName": race_name, "Constructor": ctor,
            "Driver1": d1, "Points1": p1,
            "Driver2": d2, "Points2": p2,
            "Winner": winner,
        })
    return pd.DataFrame(rows)


def build_points_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Driver × Round pivot of points scored (for sparklines and heatmap)."""
    if df.empty:
        return pd.DataFrame()
    return df.pivot_table(
        index="Driver", columns="Round", values="Points", aggfunc="sum"
    ).fillna(0)


def build_position_delta_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Driver × Round pivot of (GridPosition − Position) — positions gained/lost."""
    if df.empty:
        return pd.DataFrame()
    return df.pivot_table(
        index="Driver", columns="Round",
        values="PositionsGained", aggfunc="sum",
    ).fillna(0)
