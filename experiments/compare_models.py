"""Which algorithm predicts pit stops best? Same laps, same facts, same number of warnings for all.

    pip install -r experiments/requirements.txt
    python experiments/compare_models.py          # about five minutes, writes experiments/results.md

Every model learns from 2021 to 2025 and is tested on 2026, a season none of them has seen. Each one
may give as many warnings as the model on the site does, on the laps it is most sure of, so nobody
wins by simply warning more often. The range says how much the result moves when the season had
consisted of other races: 1,000 seasons drawn from the same races.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import bilstm
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from src.config import PIT_DECISION_THRESHOLD, TEST_YEARS, TRAIN_YEARS
from src.data.history import load_history
from src.data.processor import get_feature_columns, modelling_rows, prepare_X_y
from src.models.pitstop import stop_recall, train_binary

SHIPPED, SEQUENCE = "XGBoost (on the site)", "BiLSTM neural network"


def rivals() -> dict:
    return {
        "LightGBM": LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=24, min_child_samples=60, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.3, reg_lambda=5, verbose=-1, random_state=1),
        "Random forest": RandomForestClassifier(300, min_samples_leaf=10, max_features=0.25, n_jobs=-1, random_state=1),
        "Logistic regression": make_pipeline(QuantileTransformer(n_quantiles=200, random_state=1), LogisticRegression(C=0.3, max_iter=400)),
    }


def predictions(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Chance of a stop for every test lap, per model."""
    cols = get_feature_columns()
    (X, y, _), (Z, _, _) = prepare_X_y(train), prepare_X_y(test)
    out = {SHIPPED: train_binary(X, y, cols).predict_proba(pd.DataFrame(Z, columns=cols))[:, 1]}
    for name, model in rivals().items():
        start = time.time()
        out[name] = model.fit(X, y).predict_proba(Z)[:, 1]
        print(f"{name}: {time.time() - start:.0f} s", flush=True)
    out[SEQUENCE] = bilstm.predict(bilstm.train(train, cols), test, cols)
    out["Average of XGBoost and BiLSTM"] = (out[SHIPPED] + out[SEQUENCE]) / 2
    return out


def spread(right: np.ndarray, race: np.ndarray, warned: np.ndarray, draws: int = 1000) -> tuple[float, float]:
    """The middle 95% of the share of right warnings when the races of the season are drawn again."""
    hits, alerts = np.bincount(race, right & warned), np.bincount(race, warned)
    pick = np.random.default_rng(0).integers(0, len(hits), (draws, len(hits)))
    return tuple(np.percentile(hits[pick].sum(1) / alerts[pick].sum(1), [2.5, 97.5]))


def main() -> None:
    train, test = (modelling_rows(load_history(years)).reset_index(drop=True) for years in (TRAIN_YEARS, TEST_YEARS))
    stops = test["WillPitInN"].to_numpy() == 1
    race = pd.factorize(test["EventName"])[0]
    chances = predictions(train, test)
    budget = int((chances[SHIPPED] >= PIT_DECISION_THRESHOLD).sum())

    lines = []
    for name, chance in chances.items():
        warned = np.zeros(len(test), bool)
        warned[np.argsort(-chance, kind="stable")[:budget]] = True
        low, high = spread(stops, race, warned)
        found, total = stop_recall(test, warned.astype(float), 0.5)
        lines.append((stops[warned].mean(), f"| {name} | {stops[warned].mean():.1%} | {low:.0%} to {high:.0%} | {found} of {total} |"))
    table = "\n".join([
        "| Model | Warnings that were right | Range | Stops warned about |", "|---|---|---|---|",
        *(line for _, line in sorted(lines, reverse=True)),
        f"| Warning on any lap | {stops.mean():.1%} | | |",
    ])
    text = (f"Trained on {TRAIN_YEARS[0]} to {TRAIN_YEARS[-1]} ({len(train):,} laps), tested on {TEST_YEARS[0]} "
            f"({len(test):,} laps, {race.max() + 1} races, dry and wet). {budget:,} warnings each.\n\n{table}\n")
    (ROOT / "experiments" / "results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
