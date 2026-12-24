"""
Prefect flows — orchestrated F1 data pipeline.

Three flows, each runnable independently or chained:

  ingest_race_flow   — fetch one race (FastF1 + Jolpica) → DuckDB raw layer
  transform_flow     — run dbt to build staging + mart tables from raw layer
  full_season_flow   — loop all rounds for a year, ingest each, then transform

Run locally:
  python -m pipelines.flows               # full pipeline for TRAIN_YEARS
  python -m pipelines.flows 2024 1        # single race: 2024 round 1

Schedule in Prefect UI / CLI:
  prefect deployment run full-season-pipeline/default
"""

import logging
import subprocess
import sys
from pathlib import Path

from prefect import flow, task, get_run_logger
from prefect.tasks import task_input_hash
from datetime import timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

log = logging.getLogger(__name__)

DBT_PROJECT_DIR = str(Path(__file__).parent.parent / "dbt_f1")
DBT_PROFILES_DIR = DBT_PROJECT_DIR


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

@task(
    name="fetch-fastf1-laps",
    retries=2,
    retry_delay_seconds=30,
    cache_key_fn=task_input_hash,
    cache_expiration=timedelta(hours=24),
)
def task_fetch_laps(year: int, gp: str):
    logger = get_run_logger()
    from pipelines.ingest import fetch_fastf1_laps
    laps = fetch_fastf1_laps(year, gp)
    logger.info("Fetched %d laps for %d %s", len(laps), year, gp)
    return laps


@task(
    name="fetch-jolpica-results",
    retries=3,
    retry_delay_seconds=15,
    cache_key_fn=task_input_hash,
    cache_expiration=timedelta(hours=24),
)
def task_fetch_results(year: int, round_num: int):
    logger = get_run_logger()
    from pipelines.ingest import fetch_jolpica_results
    results = fetch_jolpica_results(year, round_num)
    logger.info("Fetched %d result rows for %d round %d", len(results), year, round_num)
    return results


@task(name="load-to-warehouse")
def task_load_to_warehouse(laps, results):
    logger = get_run_logger()
    from pipelines.ingest import load_laps_to_warehouse, load_results_to_warehouse
    n_laps = load_laps_to_warehouse(laps)
    n_results = load_results_to_warehouse(results)
    logger.info("Warehouse: %d laps + %d results loaded", n_laps, n_results)


@task(name="dbt-run-transforms")
def task_dbt_run():
    """Run dbt to rebuild staging + mart tables from the raw layer."""
    logger = get_run_logger()
    logger.info("Running dbt transforms (project: %s)", DBT_PROJECT_DIR)

    result = subprocess.run(
        ["dbt", "run", "--project-dir", DBT_PROJECT_DIR, "--profiles-dir", DBT_PROFILES_DIR],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.error("dbt run failed:\n%s", result.stderr)
        raise RuntimeError(f"dbt run failed:\n{result.stderr}")

    logger.info("dbt run completed:\n%s", result.stdout[-2000:])


@task(name="dbt-test")
def task_dbt_test():
    """Run dbt tests to validate the transformed data."""
    logger = get_run_logger()
    result = subprocess.run(
        ["dbt", "test", "--project-dir", DBT_PROJECT_DIR, "--profiles-dir", DBT_PROFILES_DIR],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.warning("dbt tests failed (non-blocking):\n%s", result.stdout)
    else:
        logger.info("dbt tests passed")


# ---------------------------------------------------------------------------
# Flows
# ---------------------------------------------------------------------------

@flow(name="ingest-race", log_prints=True)
def ingest_race_flow(year: int, gp: str, round_num: int) -> None:
    """Ingest one race from FastF1 + Jolpica into the DuckDB raw layer."""
    laps = task_fetch_laps(year, gp)
    results = task_fetch_results(year, round_num)
    task_load_to_warehouse(laps, results)


@flow(name="transform", log_prints=True)
def transform_flow() -> None:
    """Run dbt to rebuild all staging + mart tables. Run after any ingestion."""
    task_dbt_run()
    task_dbt_test()


@flow(name="full-season-pipeline", log_prints=True)
def full_season_flow(years: list[int] | None = None) -> None:
    """End-to-end pipeline: fetch all rounds for given years, load to warehouse, transform.

    This is the main flow for scheduled runs. The Prefect deployment triggers
    this on a cron schedule; pass years=None to use the config default.
    """
    from prefect import get_run_logger
    logger = get_run_logger()

    if years is None:
        from src.config import TEST_YEARS, TRAIN_YEARS
        years = TRAIN_YEARS + TEST_YEARS

    from pipelines.ingest import fetch_jolpica_schedule

    for year in years:
        logger.info("Processing season %d", year)
        try:
            schedule = fetch_jolpica_schedule(year)
        except Exception as exc:
            logger.warning("Could not fetch schedule for %d: %s", year, exc)
            continue

        for race in schedule:
            try:
                ingest_race_flow(year=year, gp=race["race_name"], round_num=race["round"])
            except Exception as exc:
                logger.warning("Skipping %d %s: %s", year, race["race_name"], exc)

    transform_flow()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) == 3:
        # python -m pipelines.flows 2024 1
        yr, rnd = int(sys.argv[1]), int(sys.argv[2])
        from pipelines.ingest import fetch_jolpica_schedule
        schedule = fetch_jolpica_schedule(yr)
        race = next((r for r in schedule if r["round"] == rnd), None)
        if race is None:
            print(f"Round {rnd} not found in {yr} schedule.")
            sys.exit(1)
        ingest_race_flow(year=yr, gp=race["race_name"], round_num=rnd)
        transform_flow()
    else:
        full_season_flow()
