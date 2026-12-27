# FaastF1

Will this car stop for tyres in the next three laps? FaastF1 answers that for every driver on every lap of
112 Formula 1 races, and shows how often it was right.

**[Open the site](https://iustinpoleac.github.io/FaastF1/)** · [How it works](https://iustinpoleac.github.io/FaastF1/how-it-works/) · [A box call that came true](https://iustinpoleac.github.io/FaastF1/races/2026-austrian/?lap=18&driver=PIA)

[![publish](https://github.com/IustinPoleac/FaastF1/actions/workflows/publish.yml/badge.svg)](https://github.com/IustinPoleac/FaastF1/actions/workflows/publish.yml)
[![security](https://github.com/IustinPoleac/FaastF1/actions/workflows/security.yml/badge.svg)](https://github.com/IustinPoleac/FaastF1/actions/workflows/security.yml)

![The replay of the 2026 Austrian Grand Prix: running order, tyres and pit chance per driver](docs/screenshot.png)

## How good is it?

Every race is predicted by a model trained only on the races before it, the way it would have been on that day.
There are two calls: "stop likely" from 25% and "box" from 50%.

| 2026 | Dry, 21 races | Wet, 2 races |
| --- | --- | --- |
| Stops called at least likely in the three laps before | 381 of 642 (59%) | 68 of 128 (53%) |
| Those calls followed by a stop within three laps | 38% | 61% |
| Stops with a box call in the three laps before | 179 of 642 (28%) | 29 of 128 (23%) |
| Box calls followed by a stop within three laps | 54% | 85% |
| The same for an average lap | 8% | 15% |

So a "likely" call is right almost five times as often as a random lap, and still wrong more often than not. The model
learns what teams usually do, not what would have been fastest. It fails under one-off rules (Monaco and Qatar 2025),
and in the rain it does not predict the tyre, because there it guessed worse than always picking the intermediate.

The 25% level was chosen on 2023 to 2025. The 50% level was added after the 2026 results were known, so 2027 is its
first real test.

## How it fits together

```mermaid
flowchart LR
  subgraph sources [Free sources]
    A[FastF1 and OpenF1<br/>laps, tyres, positions]
    B[Jolpica<br/>results, qualifying]
  end
  A --> C[Clean laps<br/>src/data]
  C --> D[What was known<br/>25 s after each lap<br/>60 inputs]
  D --> E[(training/<br/>one file per race)]
  E --> F[Model trained again<br/>before every race<br/>src/models]
  D --> F
  F --> G[JSON files<br/>src/export]
  B --> G
  G --> H[Website<br/>web/]
  F --> I[Dashboard and API<br/>for local use]
  H --> J{All checks<br/>pass?}
  J -->|yes| K[GitHub Pages]
  J -->|no| L[Nothing changes]
```

Every Monday, GitHub Actions adds the races run since the last update, tests the new data, saves it and publishes the
site. If a check fails, the site stays as it was and an issue is opened.

## Choices, and why

| Choice | Instead of | Why |
| --- | --- | --- |
| Train again before every race | One split into training and test | A random split puts laps of the same race on both sides and makes the model look better than it is |
| Cut the data off 25 seconds after the car crosses the line | Everybody's lap N | The leader finishes lap N up to a minute before the last car. Using all of lap N tells the model about safety cars that come out later |
| XGBoost | LightGBM, random forest, logistic regression, neural network | Level with LightGBM and ahead of the rest. The neural network came last: [comparison](experiments/results.md) |
| Three laps ahead | Five laps | Five would raise the score, but a warning that vague is no use to a pit wall |
| Real percentages | Giving stops more weight in training | Weighting finds more stops, but then "30%" no longer means 30% |
| Static site (Astro) | A running Streamlit app | Opens at once, costs nothing, cannot go down, and has no server to attack |
| Word search for the AI strategist | A vector database | The library has a few dozen passages. The database added 100 MB and packages with known holes |

What did not help, so you do not have to try it: more seasons (twice the races gave 1.4 points), fresh tyre sets,
practice pace, pit lane time as an input, and team radio (only 5% of stops had a public message shortly before).

## How it is tested

- **Python, 113 tests.** Races cut off at the moment of a prediction must give the same inputs
  (`tests/test_field.py`). Two real races, one dry and one wet, are exported again and compared with what is on the
  site. Every tab of the dashboard is opened. Nothing in the tests uses the internet.
- **Browser, 66 tests** on a desktop and a phone screen: every kind of page in both themes, the replay against its data
  file, keyboard, printing, no JavaScript, broken links, and an accessibility check (WCAG 2.2 AA) on every part.
- **Security:** all packages against known holes and a code scan, on every push and every Monday.

## Run it

Website, with Node 22.23 or newer:

```sh
cd web
npm install
npm run dev
```

Dashboard, with Python 3.13:

```sh
python -m venv .venv
.venv/Scripts/activate            # Windows. On Mac and Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app/dashboard/main.py
```

Dashboard and model API together: `docker compose up --build`, then open http://localhost:8000.
For the AI strategist, also install `requirements-agent.txt` and put `ANTHROPIC_API_KEY=...` in a `.env` file.

| Job | Command |
| --- | --- |
| Add new races to the site | `python scripts/export_site.py --years 2026` |
| Do all races again after changing the model | the same with every year and `--rebuild` |
| Train and test the saved models | `python -m src.models.pitstop` |
| Compare algorithms | `python experiments/compare_models.py` |
| See whether new races differ from the training data | `python -m src.monitoring.run --year 2026` |
| Python tests and style | `pip install -r requirements-test.txt`, then `pytest` and `ruff check .` |
| Browser tests | `cd web`, `npx playwright install chromium`, then `npm test` |

## Find your way

| Folder | What is in it |
| --- | --- |
| `src/data/` | Getting and cleaning laps, the inputs of the model (`processor.py`, `field.py`), overtakes, pit times |
| `src/models/` | Training, testing, prediction sets, explanations, tyre wear |
| `src/export/` | The JSON files behind the website |
| `src/app/dashboard/` | Streamlit workbench with eleven detailed views |
| `api/` | FastAPI service around the same models |
| `web/` | The website: Astro, plain TypeScript, no framework in the browser |
| `experiments/` | The comparison of algorithms |
| `training/`, `artifacts/` | Model inputs of every race since 2021, and the saved models with their results |

More on the sources and how overtakes are found: [docs/data.md](docs/data.md).

## Notice

This project is unofficial and is not associated in any way with the Formula 1 companies. F1, FORMULA ONE,
FORMULA 1, FIA FORMULA ONE WORLD CHAMPIONSHIP, GRAND PRIX and related marks are trade marks of Formula One
Licensing B.V.
