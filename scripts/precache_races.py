"""
Pre-cache F1 race data to Parquet files for fast dashboard loading.

Run once (or at the start of a new season):
    python scripts/precache_races.py

This downloads all races via FastF1, enriches them with gap/SC/teammate
features, runs the full ML pipeline (Kalman, feature matrix, degradation,
labels), and saves all outputs as compressed Parquet files under data/parquet/.

Dashboard startup time drops from ~30s (FastF1 network + ~1s pipeline)
to ~0.5s (Parquet reads only).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import pandas as pd
import fastf1

from src.data.fetcher import load_session, get_laps, enrich_laps, _is_wet_race, get_weather, _compute_lap_sc_flags

PARQUET_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "parquet")
INDEX_PATH = os.path.join(PARQUET_DIR, "index.parquet")


def _safe_event_name(event_name: str) -> str:
    """Whitelist event-name characters so it can never escape PARQUET_DIR.

    Keeps only word chars, spaces, and hyphens (then maps spaces→_ , /→-).
    Strips path separators, '..', drive letters, etc. Raises on an empty result.
    """
    import re
    cleaned = re.sub(r"[^\w \-]", "", str(event_name), flags=re.UNICODE)
    cleaned = cleaned.replace(" ", "_").replace("/", "-").strip("._-")
    if not cleaned:
        raise ValueError(f"Event name {event_name!r} has no path-safe characters")
    return cleaned


def parquet_path(year: int, event_name: str) -> str:
    safe_name = _safe_event_name(event_name)
    path = os.path.abspath(os.path.join(PARQUET_DIR, f"{int(year)}_{safe_name}.parquet"))
    # Defence in depth: ensure the resolved path stays inside PARQUET_DIR.
    if os.path.commonpath([path, os.path.abspath(PARQUET_DIR)]) != os.path.abspath(PARQUET_DIR):
        raise ValueError(f"Refusing path outside cache dir: {path}")
    return path


def derived_paths(year: int, event_name: str) -> dict[str, str]:
    """Paths for the pre-computed derived DataFrames alongside the laps file."""
    base = parquet_path(year, event_name).replace(".parquet", "")
    return {
        "kf":    base + "_kf.parquet",
        "feat":  base + "_feat.parquet",
        "deg":   base + "_deg.parquet",
        "label": base + "_label.parquet",
    }


def _clean_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Convert timedelta columns to float seconds; drop un-serialisable objects."""
    df = df.copy()
    for col in df.select_dtypes(include=["timedelta64[ns]"]).columns:
        df[col + "Seconds"] = df[col].dt.total_seconds()
        df = df.drop(columns=[col])
    return df


def save_race(year: int, event_name: str, exclude_wet: bool = True) -> bool:
    """Load, enrich, run pipeline, and save one race. Returns True on success."""
    path = parquet_path(year, event_name)
    dpaths = derived_paths(year, event_name)

    if os.path.exists(path) and all(os.path.exists(p) for p in dpaths.values()):
        print(f"  [OK] Already cached: {year} {event_name}")
        return True

    try:
        session = load_session(year, event_name)
        laps = get_laps(session)
        weather = get_weather(session)

        if exclude_wet and _is_wet_race(weather):
            print(f"  [WET] Skipping: {year} {event_name}")
            return False

        laps["Year"] = year
        laps["EventName"] = event_name
        laps = enrich_laps(laps, session, event_name)
        laps = _clean_for_parquet(laps)

        if not os.path.exists(path):
            laps.to_parquet(path, index=False, compression="snappy")
            print(f"  [SAVED] {year} {event_name} ({len(laps)} laps) -> {path}")

        # Compute and save the derived DataFrames so the dashboard can load them
        # instantly without running the pipeline on every startup.
        from src.models.degradation_kalman import fit_kalman_per_stint
        from src.data.processor import build_feature_matrix
        from src.models.degradation import fit_degradation_rates
        from src.data.labeler import add_strategic_labels

        kf_df   = None
        feat_df = None
        deg_df  = None

        if not os.path.exists(dpaths["kf"]):
            kf_df = fit_kalman_per_stint(laps)
            _clean_for_parquet(kf_df).to_parquet(dpaths["kf"], index=False, compression="snappy")

        if not os.path.exists(dpaths["feat"]):
            feat_df = build_feature_matrix(laps, use_kalman=True)
            _clean_for_parquet(feat_df).to_parquet(dpaths["feat"], index=False, compression="snappy")

        if not os.path.exists(dpaths["deg"]):
            deg_df = fit_degradation_rates(laps)
            _clean_for_parquet(deg_df).to_parquet(dpaths["deg"], index=False, compression="snappy")

        if not os.path.exists(dpaths["label"]):
            # Reuse frames already computed this run; only fall back to disk for
            # partial-cache runs where some files existed before this invocation.
            _feat = feat_df if feat_df is not None else pd.read_parquet(dpaths["feat"])
            _deg  = deg_df  if deg_df  is not None else pd.read_parquet(dpaths["deg"])
            compound_median_deg = (
                _deg.groupby("Compound")["DegRate"].median().to_dict()
                if not _deg.empty else None
            )
            label_df = add_strategic_labels(_feat, compound_median_deg)
            if label_df is not None:
                _clean_for_parquet(label_df).to_parquet(dpaths["label"], index=False, compression="snappy")

        print(f"  [DERIVED] {year} {event_name} pipeline cached")

        # ── Weekend context: qualifying + sprint parquet ─────────────────────
        try:
            from src.data.qualifying import save_weekend_data
            save_weekend_data(year, event_name)
            print(f"  [WEEKEND] {year} {event_name} quali/sprint cached")
        except Exception as we:
            print(f"  [WEEKEND-WARN] {year} {event_name} - {we}")

        return True

    except Exception as e:
        print(f"  [FAIL] {year} {event_name} - {e}")
        return False


def build_index(years: list[int]) -> None:
    """Rebuild the race index (year, event_name, path) from cached files."""
    records = []
    for year in years:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, event in schedule.iterrows():
            path = parquet_path(year, event["EventName"])
            if os.path.exists(path):
                records.append({
                    "Year": year,
                    "EventName": event["EventName"],
                    "Country": event.get("Country", ""),
                    "Path": path,
                })
    if records:
        pd.DataFrame(records).to_parquet(INDEX_PATH, index=False)
        print(f"\nIndex saved: {len(records)} races -> {INDEX_PATH}")


def _heal_sc_flags(laps: pd.DataFrame) -> pd.DataFrame:
    """Re-compute SafetyCar/VSC from TrackStatus when the cached column is all-zero.

    Caches built before the SC fix have SafetyCar=0 for every row. If the
    Parquet includes TrackStatus (caches built after the fix do), we can
    re-derive the flags without hitting the FastF1 API.
    Old caches that lack TrackStatus are returned unchanged; the user must
    delete and re-run precache_races.py for those files.
    """
    if "TrackStatus" not in laps.columns:
        return laps

    sc_missing_or_zero = (
        "SafetyCar" not in laps.columns
        or laps["SafetyCar"].fillna(0).astype(int).sum() == 0
    )
    if not sc_missing_or_zero:
        return laps

    lap_flags = _compute_lap_sc_flags(laps[["LapNumber", "TrackStatus"]])
    merged = laps[["LapNumber"]].merge(lap_flags, on="LapNumber", how="left")
    laps = laps.copy()
    laps["SafetyCar"] = merged["_sc"].fillna(0).astype(int).values
    laps["VSC"]       = merged["_vsc"].fillna(0).astype(int).values
    return laps


def load_race_fast(year: int, event_name: str) -> pd.DataFrame:
    """Load a single race from Parquet cache.

    Raises FileNotFoundError when the race is not cached so callers can
    show a proper spinner and set the correct load_source label.
    Use scripts/precache_races.py to populate the cache first.
    Applies _heal_sc_flags to fix SC data in caches built before the SC fix.
    """
    path = parquet_path(year, event_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Not cached: {year} {event_name}. Run precache_races.py first.")
    return _heal_sc_flags(pd.read_parquet(path))


def load_race_derived(year: int, event_name: str) -> dict[str, pd.DataFrame | None]:
    """
    Load pre-computed derived DataFrames for a race.

    Returns a dict with keys 'kf', 'feat', 'deg', 'label'.
    Any file that doesn't exist returns None (caller must compute it).
    """
    dpaths = derived_paths(year, event_name)
    result: dict[str, pd.DataFrame | None] = {}
    for key, path in dpaths.items():
        try:
            result[key] = pd.read_parquet(path) if os.path.exists(path) else None
        except Exception:
            result[key] = None
    return result


def load_all_fast(years: list[int]) -> pd.DataFrame:
    """Load all cached races for the given years into one DataFrame.

    Routes through the same cached-laps reader as `load_race_fast` so SC/VSC
    healing is applied consistently for both single-race and multi-race paths.
    """
    dfs = []
    for year in years:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, event in schedule.iterrows():
            path = parquet_path(year, event["EventName"])
            if os.path.exists(path):
                dfs.append(_heal_sc_flags(pd.read_parquet(path)))
    if not dfs:
        raise FileNotFoundError("No cached races found. Run precache_races.py first.")
    return pd.concat(dfs, ignore_index=True)


def get_available_races() -> pd.DataFrame:
    """Return index of all cached races."""
    if not os.path.exists(INDEX_PATH):
        return pd.DataFrame(columns=["Year", "EventName", "Country", "Path"])
    return pd.read_parquet(INDEX_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-cache F1 races to Parquet.")
    parser.add_argument(
        "--years", nargs="+", type=int,
        default=[2021, 2022, 2023, 2024, 2025],
        help="Seasons to cache (default: 2021 2022 2023 2024 2025)",
    )
    parser.add_argument(
        "--include-wet", action="store_true",
        help="Also cache wet races (excluded by default)",
    )
    parser.add_argument(
        "--race", type=str, default=None,
        help="Cache only this specific race name (e.g. 'Bahrain Grand Prix')",
    )
    args = parser.parse_args()

    os.makedirs(PARQUET_DIR, exist_ok=True)
    print(f"Parquet directory: {PARQUET_DIR}\n")

    for year in args.years:
        print(f"-- {year} ----------------------------------")
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, event in schedule.iterrows():
            name = event["EventName"]
            if args.race and args.race.lower() not in name.lower():
                continue
            save_race(year, name, exclude_wet=not args.include_wet)

    build_index(args.years)
    print("\nDone. Run the dashboard with:")
    print("  python src/app/dash_app.py")
