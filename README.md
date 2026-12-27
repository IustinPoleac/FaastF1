# FaastF1

Predicts pit stops in Formula 1 races and shows the prediction lap by lap.

**See it live: https://iustinpoleac.github.io/FaastF1/**

| Part | What it is | Where |
| --- | --- | --- |
| Public site | Static site: every race since 2021 with replay, strategy, pace, tyre wear, positions, overtakes on a 3D track map, driver comparison and qualifying, plus season standings | `web/` |
| Dashboard | Streamlit workbench with eleven detailed views, for local use | `src/app/dashboard/` |
| Model API | FastAPI service around the same models | `api/` |
| Models | XGBoost for "stop within 3 laps?" and "which tyre?", optional BiLSTM | `src/models/` |

## How good is it?

On the site, every race is predicted by a model trained only on the races before it. There are two calls:
"stop likely" from 25% and "box" from 50%.

| 2026 | Dry, 21 races | Wet, 2 races |
| --- | --- | --- |
| Stops called at least likely in the three laps before | 381 of 642 (59%) | 68 of 128 (53%) |
| Those calls followed by a stop within three laps | 38% | 61% |
| Stops with a box call in the three laps before | 179 of 642 (28%) | 29 of 128 (23%) |
| Box calls followed by a stop within three laps | 54% | 85% |
| The same for an average lap | 8% | 15% |
| ROC AUC | 0.84 | 0.84 |

The saved models in `artifacts/`, trained on 2021 to 2025 only, do almost as well on 2026 (390 of 642 stops, 38%
right). `artifacts/metrics.json` has all their numbers. The 25% level was chosen on 2023 to 2025. The 50% level was
added after the 2026 results were known, so 2027 is its first real test.

The model learns what teams usually do, not what would have been fastest. It fails under one-off rules
(Monaco and Qatar 2025). In the rain it predicts stops but not the tyre: there it guessed worse than always picking
the intermediate.

On every lap it only sees what was known 25 seconds after the car crossed the line. `tests/test_field.py` checks this by
cutting races off at that moment: the inputs must not change.

## Run the dashboard

Python 3.13.

```powershell
python -m venv "$HOME\venvs\faastf1"
& "$HOME\venvs\faastf1\Scripts\python.exe" -m pip install -r requirements.txt
& "$HOME\venvs\faastf1\Scripts\python.exe" -m streamlit run src/app/dashboard/main.py
```

Optional extras: `requirements-lstm.txt` for the neural network, `requirements-agent.txt` for the AI strategist
(put `ANTHROPIC_API_KEY=...` in a `.env` file).

## Run the site

Node 22.23 or newer.

```powershell
cd web
npm install
npm run dev
```

`.github/workflows/site.yml` publishes it to GitHub Pages and adds new races every Monday. Each new race is
predicted by a model trained on everything before it, then joins the training data in `training/`.
Enable it once under Settings > Pages > Source: GitHub Actions. Site name and links live in `web/src/lib/site.ts`.
Colours and the speed of every transition are at the top of `web/src/styles/global.css`.

## Common jobs

```powershell
python scripts/export_site.py --years 2026     # add new races to the site
python scripts/precache_races.py --years 2026  # prepare races for the dashboard
python -m src.models.pitstop                   # retrain and test
python -m src.monitoring.run --year 2026       # has the data drifted?
pytest                                         # tests
```

## Where the laps come from

FastF1 reads Formula 1's timing archive, which has asked for an F1TV login since 15 October 2026. When FastF1 has no
data for a race, `src/data/openf1.py` gets it from [OpenF1](https://openf1.org) instead: free, no key, seasons from
2023. It repairs the holes in that feed (lost laps, tyre changes logged on the wrong lap, red flags logged as text) and returns the same columns.
Races already in `data/parquet/` are never downloaded again. That folder is not in git, but `training/` is: one small
file per race with the model inputs, so the models can be retrained anywhere without the old laps.

## Where the overtakes come from

OpenF1 logs when a place changed hands, not where, and mixes real passes with places won in the pits.
`src/data/overtakes.py` draws the lap from the cars' positions, follows both cars along it and finds the point where
one goes by the other. It leaves out lap 1, safety cars and red flags, pit stops, cars that were barely moving, and two
cars that swapped back within 8 seconds. Positions arrive about four times a second, so a pass is right to the corner,
not to the metre, and totals can differ from published counts, which use other rules. When the feed has good positions
for under 90% of the laps (Monaco and Hungary 2026), the race gets its track from qualifying and no list of passes.

A new race takes about 40 seconds and is kept in `data/overtakes/`. Corner numbers come from the
[MultiViewer](https://multiviewer.app) circuit maps.

## Layout

```
src/data/fetcher.py     raw laps, real gaps, pit stop labels
src/data/openf1.py      second source for laps, used when FastF1 has none
src/data/overtakes.py   track shape and where every pass happened
src/data/jolpica.py     results, qualifying and calendar
src/data/analysis.py    undercuts, tyre wear, where a stop drops you
src/data/season.py      standings and teammate battles
src/data/processor.py   features (only what was known on that lap)
src/data/field.py       features about the other cars, replayed on the race clock
src/data/history.py     training data, one file per race in training/
src/data/pit_times.py   seconds lost by a stop at each circuit, for the rejoin position
src/data/cache.py       versioned race cache; bump SCHEMA_VERSION when columns change
src/data/races.py       one race with everything derived from it
src/models/pitstop.py   training, testing, prediction sets, explanations
scripts/export_site.py  static data for the site
training/               model inputs of every race since 2021
artifacts/              trained models and their test results
pipelines/, dbt_f1/     optional SQL warehouse (Prefect, DuckDB, dbt)
legacy/                 earlier dashboards, kept for reference
```

## Notice

This project is unofficial and is not associated in any way with the Formula 1 companies. F1, FORMULA ONE,
FORMULA 1, FIA FORMULA ONE WORLD CHAMPIONSHIP, GRAND PRIX and related marks are trade marks of Formula One
Licensing B.V. Data: [FastF1](https://docs.fastf1.dev/), [OpenF1](https://openf1.org/), [MultiViewer](https://multiviewer.app/) and [Jolpica](https://github.com/jolpica/jolpica-f1).
