"""Prepare races ahead of time so the app opens them instantly.

    python scripts/precache_races.py --years 2026
    python scripts/precache_races.py --years 2024 --race "Japanese Grand Prix"

Races already cached for the current SCHEMA_VERSION are skipped.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import fastf1  # noqa: E402

from src.data.cache import RACE_DIR  # noqa: E402
from src.data.fetcher import init_cache  # noqa: E402
from src.data.races import load_race  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", nargs="+", type=int, required=True)
    parser.add_argument("--race", help="only races whose name contains this text")
    parser.add_argument("--weekend", action="store_true", help="also fetch qualifying and sprint sessions")
    args = parser.parse_args()

    init_cache()
    print(f"Race cache: {RACE_DIR}")
    failed = 0
    for year in args.years:
        for name in fastf1.get_event_schedule(year, include_testing=False)["EventName"].dropna():
            if args.race and args.race.lower() not in name.lower():
                continue
            try:
                race = load_race(year, name)
                print(f"  ok    {year} {name} ({len(race.all_laps)} laps)")
                if args.weekend:
                    from src.data.qualifying import save_weekend_data
                    save_weekend_data(year, name)
            except Exception as exc:
                failed += 1
                print(f"  skip  {year} {name}: {type(exc).__name__}")
    print(f"Done, {failed} race(s) unavailable. Start the app with:\n  streamlit run src/app/dashboard/main.py")


if __name__ == "__main__":
    main()
