/*
  stg_race_results — cleaned race result records from raw.race_results.

  Jolpica returns string positions ("1", "R" for retired); this model
  casts and categorises them so downstream models can filter on numeric position.
*/

WITH source AS (
    SELECT * FROM raw.race_results
),

cleaned AS (
    SELECT
        CAST(year AS INTEGER)                            AS year,
        CAST(round_number AS INTEGER)                    AS round_number,
        TRIM(race_name)                                  AS race_name,
        UPPER(TRIM(driver_code))                         AS driver_code,
        TRIM(driver_name)                                AS driver_name,
        TRIM(constructor)                                AS constructor,
        CAST(COALESCE(grid_position, 0) AS INTEGER)      AS grid_position,
        CAST(COALESCE(finish_position, 0) AS INTEGER)    AS finish_position,
        CAST(COALESCE(points, 0) AS DOUBLE)              AS points,
        TRIM(COALESCE(status, 'Unknown'))                AS status,
        CAST(fastest_lap_rank AS INTEGER)                AS fastest_lap_rank,
        -- Derived: did the driver finish (not retired/dsq)?
        CASE
            WHEN TRIM(status) IN ('Finished', 'Lapped') OR status LIKE '+%'
            THEN TRUE ELSE FALSE
        END                                              AS classified_finisher
    FROM source
    WHERE year IS NOT NULL
      AND round_number IS NOT NULL
)

SELECT * FROM cleaned
