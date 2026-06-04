"""
Pre-cache F1 season standings data from the Ergast API.

Run once per season (or after each new race weekend to pick up the latest round):
    python scripts/precache_season.py --season 2024
    python scripts/precache_season.py --season 2024 2023 2022 2021

Saves to data/parquet/:
    season_{year}_results.parquet   — one row per driver per race event
                                       (races + sprint races combined)

The dashboard's standings module reads from this file; if it is absent,
load_season_results() falls back to a live Ergast fetch and writes the cache.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import pandas as pd

PARQUET_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "parquet")


def season_results_path(year: int) -> str:
    return os.path.join(PARQUET_DIR, f"season_{year}_results.parquet")


def _safe_int(val, default: int = 0) -> int:
    try:
        v = int(val)
        return v if v > 0 else default
    except (TypeError, ValueError):
        return default


def _parse_round(race_df: pd.DataFrame, desc_row: pd.Series,
                 year: int, rnd: int, session_type: str) -> list[dict]:
    """Extract rows from one Ergast content block."""
    rows = []
    race_name = str(desc_row.get("raceName", f"Round {rnd}"))
    race_date = pd.to_datetime(desc_row.get("raceDate", pd.NaT), errors="coerce")

    for _, row in race_df.iterrows():
        pos_raw = row.get("position")
        pos_txt = str(row.get("positionText", "")).strip()
        grid    = _safe_int(row.get("grid"), default=20)
        points  = float(row.get("points") or 0)
        status  = str(row.get("status", "")).strip()
        fl_rank = row.get("fastestLapRank")

        # Numeric finish position; non-finishers (R / D / E / N / W) get pos=20
        try:
            pos = int(pos_raw) if pd.notna(pos_raw) else 20
        except (TypeError, ValueError):
            pos = 20

        dnf = pos_txt not in {str(i) for i in range(1, 21)} or status not in (
            "Finished", *[f"+{i} Lap" for i in range(1, 10)],
            *[f"+{i} Laps" for i in range(1, 10)],
        )
        # Ergast uses "Finished" or "+N Lap(s)" for classified finishers
        # Everything else (Accident, Engine, Mechanical, …) is a DNF.
        dnf = status not in ("Finished",) and not (
            status.startswith("+") and "Lap" in status
        )

        rows.append({
            "Year":             year,
            "Round":            rnd,
            "RaceName":         race_name,
            "RaceDate":         race_date,
            "SessionType":      session_type,   # "Race" or "Sprint"
            "Driver":           str(row.get("driverCode", "")),
            "FullName":         f"{row.get('givenName', '')} {row.get('familyName', '')}".strip(),
            "Constructor":      str(row.get("constructorName", "")),
            "Position":         pos,
            "GridPosition":     grid,
            "Points":           points,
            "Status":           status,
            "DNF":              int(dnf),
            "FastestLap":       int(fl_rank == 1) if pd.notna(fl_rank) else 0,
            "PositionsGained":  grid - pos,
        })
    return rows


def fetch_season_results(year: int, verbose: bool = True) -> pd.DataFrame:
    """Fetch all race + sprint results for *year* from Ergast.

    Iterates rounds 1–28 and stops when the response is empty (season over).
    Sprint results are fetched separately and appended with SessionType='Sprint'.
    """
    from src.data.fetcher import init_cache
    init_cache()

    from fastf1.ergast import Ergast
    e = Ergast(result_type="pandas", auto_cast=True)

    all_rows: list[dict] = []

    for rnd in range(1, 29):
        # ── Race ──────────────────────────────────────────────────────────
        try:
            resp = e.get_race_results(season=year, round=rnd)
            if not resp.content or resp.content[0].empty:
                if verbose:
                    print(f"  Round {rnd}: no data — season complete")
                break
            desc = resp.description.iloc[0]
            race_rows = _parse_round(resp.content[0], desc, year, rnd, "Race")
            all_rows.extend(race_rows)
            if verbose:
                print(f"  Round {rnd:2d}: {desc['raceName'][:35]:<35} {len(race_rows):2d} drivers")
        except Exception as exc:
            if verbose:
                print(f"  Round {rnd}: race fetch error — {exc}")
            break

        # ── Sprint (optional) ─────────────────────────────────────────────
        try:
            sprint = e.get_sprint_results(season=year, round=rnd)
            if sprint.content and not sprint.content[0].empty:
                desc = sprint.description.iloc[0]
                s_rows = _parse_round(sprint.content[0], desc, year, rnd, "Sprint")
                all_rows.extend(s_rows)
                if verbose:
                    print(f"           └ Sprint: {len(s_rows)} drivers")
        except Exception:
            pass  # no sprint this round

    return pd.DataFrame(all_rows) if all_rows else pd.DataFrame()


def precache_season(year: int, force: bool = False, verbose: bool = True) -> bool:
    path = season_results_path(year)
    os.makedirs(PARQUET_DIR, exist_ok=True)

    if os.path.exists(path) and not force:
        if verbose:
            existing = pd.read_parquet(path)
            rounds = existing["Round"].nunique()
            print(f"  [OK] Already cached: {year} — {rounds} rounds")
        return True

    if verbose:
        print(f"\nFetching {year} season results from Ergast...")

    df = fetch_season_results(year, verbose=verbose)
    if df.empty:
        if verbose:
            print(f"  [FAIL] No data returned for {year}")
        return False

    df.to_parquet(path, index=False, compression="snappy")
    races   = df[df["SessionType"] == "Race"]["Round"].nunique()
    sprints = df[df["SessionType"] == "Sprint"]["Round"].nunique()
    if verbose:
        print(f"\n  Saved → {path}")
        print(f"  {races} races + {sprints} sprint weekends · {len(df)} total rows")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-cache F1 season results from Ergast.")
    parser.add_argument("--season", nargs="+", type=int, default=[2024],
                        help="Season year(s) to cache (default: 2024)")
    parser.add_argument("--force", action="store_true",
                        help="Re-fetch even if already cached")
    args = parser.parse_args()

    for year in args.season:
        precache_season(year, force=args.force)


if __name__ == "__main__":
    main()
