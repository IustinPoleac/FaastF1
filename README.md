# FaastF1 · Strategy Terminal

A Streamlit dashboard and a small ML stack on top of [FastF1](https://docs.fastf1.dev/) for analysing
F1 race strategy: tyre degradation, pit-stop probability, and compound recommendations.

## Quickstart

```bash
# Recommended: a fresh virtualenv
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell
# source .venv/bin/activate       # macOS/Linux

pip install -r requirements.txt

# Run the app
streamlit run src/app/dashboard/main.py
```

The first race load downloads session data via FastF1 and caches it under `data/`.

## Project layout

```
src/
  app/
    dashboard/                  # Streamlit dashboard (active app)
      main.py                   # entry: `streamlit run src/app/dashboard/main.py`
      components.py             # KPI / banner / section-card UI primitives
      theme.py                  # COLORS, CSS loader, Plotly theme
      sidebar.py                # season / GP / driver controls
      session.py                # SessionData dataclass + race schedule
      tabs/                     # one render fn per tab
    dashboard.py                # legacy monolith (deprecated)
    dash_app.py                 # legacy Plotly Dash UI (deprecated)
  data/
    fetcher.py                  # FastF1 wrappers + enrichment
    processor.py                # feature engineering
    labeler.py                  # strategic / forced pit labels
  models/
    pitstop.py                  # XGBoost binary + multiclass + conformal
    pitstop_lstm.py             # BiLSTM head
    degradation.py              # per-stint OLS degradation
    degradation_kalman.py       # 2-state Kalman tyre filter
  utils/helpers.py              # lap-time normalisation
  config.py                     # global constants (windows, thresholds)
scripts/
  precache_races.py             # build per-race Parquet cache + derived frames
data/                           # FastF1 + Parquet caches (gitignored by convention)
```

## Common commands

```bash
# Pre-cache one race or a whole season for instant loads in the app
python scripts/precache_races.py --years 2024
python scripts/precache_races.py --years 2024 --race "Japanese Grand Prix"

# Train pit-stop models (writes to src/models/*.pkl + conformal *.npy)
python src/models/pitstop.py
python src/models/pitstop_lstm.py
```

## Notes

- Race-scoped groupbys: feature/degradation pipelines key by `(Year, EventName, Driver, Stint, ...)`
  when those columns exist so multi-race training never collapses different GPs.
- Streamlit state: figures are cached under `fig:*` keys in `st.session_state` and cleared
  automatically on race change; tab bodies use `st.fragment` (Streamlit ≥1.33) to avoid
  rerunning every tab on every interaction.
- Theme tokens live in [src/app/dashboard/theme.py](src/app/dashboard/theme.py); CSS in
  [src/app/dashboard/styles.css](src/app/dashboard/styles.css).
