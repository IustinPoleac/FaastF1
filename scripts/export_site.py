"""Export races and predictions as static JSON for the public website.

    python scripts/export_site.py --years 2026                      # after a race weekend: adds what is new
    python scripts/export_site.py --years 2021 2022 2023 --rebuild  # every race again, after a change to the model

Honesty rule: every race is predicted by a model trained only on the races run
before it, wet ones included. So the model is retrained before each race, the
way it would have been at the time. The first season has nothing earlier to
learn from and gets no predictions.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.fetcher import init_cache
from src.data.history import update_history
from src.export.season import FIRST_YEAR, SiteExport


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", nargs="+", type=int, required=True)
    parser.add_argument("--rebuild", action="store_true", help="also do the races again that are already on the site")
    args = parser.parse_args()
    years = args.years
    if min(years) < FIRST_YEAR:
        parser.error(f"the lap data starts in {FIRST_YEAR}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fastf1").setLevel(logging.ERROR)
    init_cache()

    update_history(years)
    site = SiteExport(max(years))
    for year in years:
        site.season(year, args.rebuild)
    site.finish()


if __name__ == "__main__":
    main()
