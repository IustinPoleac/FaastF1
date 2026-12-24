"""
DuckDB warehouse connection and schema initialisation.

The warehouse is a single local file (warehouse/f1.duckdb) that acts as the
staging layer between raw ingestion and dbt-transformed feature tables.

Layer structure:
  raw.*       — unmodified data from FastF1 / Jolpica, appended per run
  main.*      — dbt output (staging + marts), rebuilt by `dbt run`
"""

import logging
from pathlib import Path

import duckdb

log = logging.getLogger(__name__)

WAREHOUSE_PATH = Path(__file__).parent.parent / "warehouse" / "f1.duckdb"


def get_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    WAREHOUSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(WAREHOUSE_PATH), read_only=read_only)


def init_schema(con: duckdb.DuckDBPyConnection) -> None:
    """Create raw tables if they don't exist. Idempotent."""
    con.execute("""
        CREATE SCHEMA IF NOT EXISTS raw;

        CREATE TABLE IF NOT EXISTS raw.laps (
            year            INTEGER     NOT NULL,
            event_name      VARCHAR     NOT NULL,
            round_number    INTEGER,
            driver          VARCHAR,
            driver_number   VARCHAR,
            team            VARCHAR,
            lap_number      INTEGER,
            lap_time_seconds DOUBLE,
            tyre_age        INTEGER,
            compound        VARCHAR,
            position        INTEGER,
            track_temp      DOUBLE,
            air_temp        DOUBLE,
            safety_car      BOOLEAN,
            vsc             BOOLEAN,
            gap_ahead       DOUBLE,
            gap_behind      DOUBLE,
            is_accurate     BOOLEAN,
            pit_stop        BOOLEAN,
            ingested_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS raw.race_results (
            year            INTEGER     NOT NULL,
            round_number    INTEGER     NOT NULL,
            race_name       VARCHAR,
            driver_code     VARCHAR,
            driver_name     VARCHAR,
            constructor     VARCHAR,
            grid_position   INTEGER,
            finish_position INTEGER,
            points          DOUBLE,
            status          VARCHAR,
            fastest_lap_rank INTEGER,
            ingested_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    con.execute("ALTER TABLE raw.laps ADD COLUMN IF NOT EXISTS pit_stop BOOLEAN")
    log.info("Warehouse schema initialised at %s", WAREHOUSE_PATH)


def table_exists(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> bool:
    result = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables "
        "WHERE table_schema = ? AND table_name = ?",
        [schema, table],
    ).fetchone()
    return result[0] > 0 if result else False


def row_count(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> int:
    if not table_exists(con, schema, table):
        return 0
    return con.execute(f"SELECT COUNT(*) FROM {schema}.{table}").fetchone()[0]
