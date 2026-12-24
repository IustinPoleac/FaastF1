/*
  f1_race_features — production-ready feature table for ML and analysis.

  Joins cleaned lap data with race results and adds race-level aggregates:
    - Pit stop indicators (did the driver pit after this lap?)
    - Lap-time degradation rate (rolling slope over last 3 laps)
    - Fuel load estimate (linear burn model)
    - Strategic context (gap rankings, stint number)

  For SQL analysis. The models are trained from the Python feature pipeline
  (src/data/processor.py), which is the reference definition.
*/

WITH laps AS (
    SELECT * FROM {{ ref('stg_laps') }}
),

results AS (
    SELECT * FROM {{ ref('stg_race_results') }}
),

-- Will the driver stop at the end of the next lap?
pit_flags AS (
    SELECT
        lap_key,
        COALESCE(LEAD(pit_stop) OVER (
            PARTITION BY year, event_name, driver ORDER BY lap_number
        ), FALSE) AS pit_on_next_lap
    FROM laps
),

-- Lap-time degradation: slope over rolling 3-lap window
deg_rates AS (
    SELECT
        lap_key,
        lap_time_seconds - LAG(lap_time_seconds, 1) OVER (
            PARTITION BY year, event_name, driver
            ORDER BY lap_number
        ) AS lap_time_delta,
        AVG(lap_time_seconds) OVER (
            PARTITION BY year, event_name, driver
            ORDER BY lap_number
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS rolling_avg_3
    FROM laps
),

-- Lap number WITHIN the current stint (resets to 0 at each pit stop).
-- A new stint begins whenever tyre_age drops vs the previous lap (a fresh set);
-- the running SUM of those resets gives a stint_id, and we number rows within it.
stints AS (
    SELECT
        lap_key,
        ROW_NUMBER() OVER (
            PARTITION BY year, event_name, driver, stint_id
            ORDER BY lap_number
        ) - 1 AS stint_lap
    FROM (
        -- Running count of stint resets → a stint_id per driver per race.
        -- (DuckDB forbids LAG nested inside SUM OVER, so the reset flag is
        -- computed one level down before the running SUM.)
        SELECT
            lap_key, year, event_name, driver, lap_number,
            SUM(is_new_stint) OVER (
                PARTITION BY year, event_name, driver ORDER BY lap_number
            ) AS stint_id
        FROM (
            SELECT
                lap_key, year, event_name, driver, lap_number,
                CASE WHEN tyre_age < COALESCE(
                        LAG(tyre_age) OVER (
                            PARTITION BY year, event_name, driver ORDER BY lap_number
                        ), tyre_age)
                     THEN 1 ELSE 0 END AS is_new_stint
            FROM laps
        )
    )
),

-- Fuel load estimate (linear burn model)
fuel AS (
    SELECT
        lap_key,
        110.0 * (1 - lap_number / MAX(lap_number) OVER (PARTITION BY year, event_name)) AS fuel_load_est
    FROM laps
),

-- Race-level aggregates for context
race_stats AS (
    SELECT
        year,
        event_name,
        MAX(lap_number)     AS total_laps,
        AVG(track_temp)     AS avg_track_temp,
        BOOL_OR(safety_car) AS had_safety_car
    FROM laps
    GROUP BY year, event_name
),

final AS (
    SELECT
        -- Identity
        l.lap_key,
        l.year,
        l.event_name,
        l.driver,
        l.driver_number,
        l.team,
        l.lap_number,
        r_stats.total_laps,

        -- Tyre state
        l.compound,
        l.tyre_age,
        s.stint_lap,

        -- Lap time features
        l.lap_time_seconds,
        COALESCE(d.lap_time_delta, 0)   AS lap_time_delta,
        COALESCE(d.rolling_avg_3, l.lap_time_seconds) AS rolling_avg_lap_time,

        -- Race context
        l.position,
        f.fuel_load_est                 AS fuel_load,
        COALESCE(l.track_temp, r_stats.avg_track_temp) AS track_temp,
        l.air_temp,

        -- Conditions
        l.safety_car,
        l.vsc,
        r_stats.had_safety_car,

        -- Strategic gaps
        l.gap_ahead,
        l.gap_behind,

        -- Pit stops
        l.pit_stop,
        l.is_accurate,
        COALESCE(p.pit_on_next_lap, FALSE) AS pit_on_next_lap,

        -- Race result context (NULL for races not yet in results table)
        res.finish_position,
        res.points,
        res.constructor,
        res.classified_finisher

    FROM laps l
    LEFT JOIN pit_flags p  USING (lap_key)
    LEFT JOIN deg_rates d  USING (lap_key)
    LEFT JOIN stints s     USING (lap_key)
    LEFT JOIN fuel f       USING (lap_key)
    LEFT JOIN race_stats r_stats ON l.year = r_stats.year AND l.event_name = r_stats.event_name
    LEFT JOIN results res ON (
        l.year = res.year
        AND l.driver = res.driver_code
        AND (
            l.event_name = res.race_name
            OR l.event_name LIKE '%' || res.race_name || '%'
        )
    )
)

SELECT * FROM final
ORDER BY year, event_name, driver, lap_number
