/*
  stg_laps — cleaned, typed lap records from raw.laps.

  Transformations applied here:
    - Cast all columns to the correct types (raw ingestion allows loose types)
    - Keep in-laps and out-laps: dropping them hides every pit stop
    - Normalise compound to upper-case
    - Cap lap_time_seconds to remove obvious outliers (e.g. pit outlap spikes)
    - Add a surrogate key for downstream joins
*/

WITH source AS (
    SELECT * FROM raw.laps
),

cleaned AS (
    SELECT
        CAST(year AS INTEGER)                                    AS year,
        TRIM(event_name)                                         AS event_name,
        round_number,
        UPPER(TRIM(driver))                                      AS driver,
        CAST(driver_number AS VARCHAR)                           AS driver_number,
        TRIM(team)                                               AS team,
        CAST(lap_number AS INTEGER)                              AS lap_number,
        CAST(lap_time_seconds AS DOUBLE)                         AS lap_time_seconds,
        CAST(tyre_age AS INTEGER)                                AS tyre_age,
        UPPER(COALESCE(TRIM(compound), 'UNKNOWN'))               AS compound,
        CAST(position AS INTEGER)                                AS position,
        CAST(track_temp AS DOUBLE)                               AS track_temp,
        CAST(air_temp AS DOUBLE)                                 AS air_temp,
        CAST(COALESCE(safety_car, FALSE) AS BOOLEAN)             AS safety_car,
        CAST(COALESCE(vsc, FALSE) AS BOOLEAN)                    AS vsc,
        LEAST(GREATEST(CAST(COALESCE(gap_ahead, 40) AS DOUBLE), 0), 40) AS gap_ahead,
        LEAST(GREATEST(CAST(COALESCE(gap_behind, 40) AS DOUBLE), 0), 40) AS gap_behind,
        CAST(COALESCE(is_accurate, TRUE) AS BOOLEAN)             AS is_accurate,
        CAST(COALESCE(pit_stop, FALSE) AS BOOLEAN)               AS pit_stop
    FROM source
    WHERE lap_time_seconds IS NOT NULL
      AND lap_time_seconds > 0
      AND lap_time_seconds < 300   -- filter outliers: >5min lap is SC/red flag outlap
),

with_key AS (
    SELECT
        year || '_' || event_name || '_' || driver || '_' || CAST(lap_number AS VARCHAR)
            AS lap_key,
        *
    FROM cleaned
)

SELECT * FROM with_key
