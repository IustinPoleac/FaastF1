"""Pit-stop prediction models (XGBoost).

Two models answer two questions:
  - pit model:      will this driver stop within the next PIT_WINDOW laps?
  - compound model: if they stop, which dry tyre do they take?

``load_multiclass()`` combines them into four probabilities that always add up
(no pit, SOFT, MEDIUM, HARD), so the tyre view can never contradict the pit view.

The pit model learns from dry and wet races together. The compound model is for
dry races only: in the rain its choice was worse than always guessing
intermediates, so the interface shows no tyre there.

The models learn what teams DID, not what would have been fastest.

Train:    python -m src.models.pitstop
Artifacts go to ``artifacts/`` (override with FAASTF1_MODEL_DIR).
"""

from __future__ import annotations

import json
import logging
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

log = logging.getLogger(__name__)

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Kept outside src/ so a Docker volume with model files never hides the code.
MODEL_DIR = os.environ.get("FAASTF1_MODEL_DIR", os.path.join(_ROOT, "artifacts"))
BINARY_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_pit.json")
MULTI_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_compound.json")
CONFORMAL_PATH = os.path.join(MODEL_DIR, "conformal.json")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

COMPOUND_NAMES = {0: "No pit", 1: "SOFT", 2: "MEDIUM", 3: "HARD"}

_PARAMS = dict(
    n_estimators=400, max_depth=5, learning_rate=0.03, subsample=0.8,
    colsample_bytree=0.3, min_child_weight=20, reg_lambda=5, random_state=42,
)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_binary(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> xgb.XGBClassifier:
    """Fit the pit model.

    No class re-weighting: it inflates every probability, and the interface
    shows these numbers to people as "chance of a stop".
    """
    model = xgb.XGBClassifier(eval_metric="logloss", **_PARAMS)
    return model.fit(pd.DataFrame(X, columns=feature_names), y, verbose=False)


def train_compound(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> xgb.XGBClassifier:
    """Fit the compound model on laps that precede a stop (y in 1..3)."""
    params = {**_PARAMS, "max_depth": 3, "n_estimators": 200}
    model = xgb.XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", **params)
    return model.fit(pd.DataFrame(X, columns=feature_names), np.asarray(y) - 1, verbose=False)


class StrategyModel:
    """Pit model and compound model combined into [no pit, SOFT, MEDIUM, HARD]."""

    def __init__(self, pit: xgb.XGBClassifier, compound: xgb.XGBClassifier) -> None:
        self.pit = pit
        self.compound = compound
        self.feature_names_in_ = pit.feature_names_in_

    def predict_proba(self, X) -> np.ndarray:
        p = self.pit.predict_proba(X)
        return np.hstack([p[:, :1], p[:, 1:2] * self.compound.predict_proba(X)])

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


# ---------------------------------------------------------------------------
# Conformal prediction sets
# ---------------------------------------------------------------------------

def conformal_scores(model, X: np.ndarray, y: np.ndarray) -> dict[str, list[float]]:
    """Sorted nonconformity scores (1 - P(true class)) for each class.

    Kept per class on purpose. Pooled over all laps, a 90% guarantee is met by
    always answering "no stop", because that is true for about 92% of laps.
    Per class, 90% of real stops and 90% of real non-stops must be covered.
    The calibration laps must come from races the model was not fitted on.
    """
    probs = model.predict_proba(X)
    y = np.asarray(y).astype(int)
    return {
        str(k): np.sort(1.0 - probs[y == k, k]).round(5).tolist()
        for k in range(probs.shape[1])
    }


def _load_scores(mode: str) -> dict[str, list[float]]:
    if not os.path.exists(CONFORMAL_PATH):
        return {}
    with open(CONFORMAL_PATH, encoding="utf-8") as fh:
        return json.load(fh).get(mode, {})


def _quantile(scores: list[float], alpha: float) -> float:
    """Finite-sample conformal quantile; 1.0 (always include) if too few scores."""
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    return 1.0 if n == 0 or rank > n else float(scores[max(rank, 1) - 1])


def predict_with_uncertainty(
    model, X: np.ndarray, alpha: float = 0.10, mode: str = "binary",
    scores: dict[str, list[float]] | None = None,
) -> dict:
    """Probabilities plus the set of outcomes still plausible at 1-alpha.

    Returns probs (N, classes), pred_class, pred_set (list of class lists),
    confidence (margin between the two likeliest classes) and threshold (the
    score cut-off for the pit class, or the widest cut-off for compounds).
    """
    probs = np.asarray(model.predict_proba(X), dtype=float)
    mode = "binary" if mode == "binary" else "multi"
    scores = _load_scores(mode) if scores is None else scores
    cut = np.array([_quantile(scores.get(str(k), []), alpha) for k in range(probs.shape[1])])
    keep = (1.0 - probs) <= cut + 1e-9
    top = np.sort(probs, axis=1)[:, ::-1]
    return {
        "probs": probs,
        "pred_class": probs.argmax(axis=1),
        "pred_set": [np.flatnonzero(row).tolist() for row in keep],
        "confidence": top[:, 0] - top[:, 1],
        "threshold": float(cut[1] if mode == "binary" else cut.max()),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_binary(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    alert = p >= threshold
    tp = int((alert & (y == 1)).sum())
    return {
        "laps": int(len(y)),
        "base_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "brier_baseline": float(y.mean() * (1 - y.mean())),
        "threshold": float(threshold),
        "precision": tp / max(int(alert.sum()), 1),
        "recall": tp / max(int((y == 1).sum()), 1),
    }


def stop_recall(df: pd.DataFrame, p: np.ndarray, threshold: float) -> tuple[int, int]:
    """(stops with at least one alert in the window before them, all stops)."""
    due = df.assign(alert=p >= threshold)
    due = due[due["WillPitInN"] == 1]
    stop_lap = due["LapNumber"] + due["LapsUntilPit"]
    hit = due.groupby([due["Year"], due["EventName"], due["Driver"], stop_lap])["alert"].any()
    return int(hit.sum()), int(len(hit))


def reliability(y: np.ndarray, p: np.ndarray, edges=(0, .05, .1, .2, .3, .4, .5, .6, 1.0)) -> list[dict]:
    """Predicted against observed stop rate, to check the percentages mean what they say."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) | (hi == 1.0))
        if m.sum() >= 30:
            out.append({"predicted": float(p[m].mean()), "observed": float(y[m].mean()), "laps": int(m.sum())})
    return out


# ---------------------------------------------------------------------------
# Fit on a set of seasons
# ---------------------------------------------------------------------------

def fit_pair(df: pd.DataFrame) -> StrategyModel:
    """Both models, fitted on every usable lap of `df`."""
    from src.data.processor import get_feature_columns, modelling_rows, prepare_X_y

    df = modelling_rows(df)
    X, y, cols = prepare_X_y(df)
    choice = df["NextCompound"].to_numpy()
    dry_stop = (choice > 0) & ~_wet(df)
    model = StrategyModel(train_binary(X, y, cols), train_compound(X[dry_stop], choice[dry_stop], cols))
    assert model.feature_names_in_.tolist() == get_feature_columns()
    return model


def _wet(df: pd.DataFrame) -> np.ndarray:
    return df["WetRace"].to_numpy(bool) if "WetRace" in df else np.zeros(len(df), bool)


def calibration_scores(df: pd.DataFrame) -> dict:
    """Scores for the prediction sets, from laps the scoring model had not seen.

    Every season after the first is scored by a model of the seasons before it, exactly how the
    models are used. Holding out random races instead kept a fifth of the data from training.
    """
    from src.data.processor import modelling_rows, prepare_X_y

    parts: dict[str, dict[str, list]] = {"binary": {}, "multi": {}}
    for year in sorted(df["Year"].unique())[1:]:
        model = fit_pair(df[df["Year"] < year])
        new = modelling_rows(df[df["Year"] == year])
        X, y, _ = prepare_X_y(new)
        choice = new["NextCompound"].to_numpy()
        known = ~_wet(new) & ~((y == 1) & (choice == 0))
        for mode, found in (("binary", conformal_scores(model.pit, X, y)),
                            ("multi", conformal_scores(model, X[known], choice[known]))):
            for k, v in found.items():
                parts[mode].setdefault(k, []).extend(v)
    return {mode: {k: sorted(v) for k, v in found.items()} for mode, found in parts.items()}


def fit_models(df: pd.DataFrame) -> tuple[StrategyModel, dict]:
    """Both models on all of `df`, and the scores for their prediction sets."""
    return fit_pair(df), calibration_scores(df)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_models(model: StrategyModel, scores: dict, metrics: dict | None = None) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.pit.save_model(BINARY_MODEL_PATH)
    model.compound.save_model(MULTI_MODEL_PATH)
    with open(CONFORMAL_PATH, "w", encoding="utf-8") as fh:
        json.dump(scores, fh)
    if metrics is not None:
        with open(METRICS_PATH, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
    log.info("Models saved to %s", MODEL_DIR)


def _load_xgb(path: str) -> xgb.XGBClassifier:
    if not os.path.exists(path):
        raise FileNotFoundError(f"No model at {path}. Train with: python -m src.models.pitstop")
    model = xgb.XGBClassifier()
    model.load_model(path)
    return model


def load_binary() -> xgb.XGBClassifier:
    return _load_xgb(BINARY_MODEL_PATH)


def load_multiclass() -> StrategyModel:
    return StrategyModel(_load_xgb(BINARY_MODEL_PATH), _load_xgb(MULTI_MODEL_PATH))


def load_metrics() -> dict:
    if not os.path.exists(METRICS_PATH):
        return {}
    with open(METRICS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def get_shap_values(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
    """Exact SHAP contributions (log-odds) per row and feature.

    XGBoost computes these itself, so the heavy ``shap`` package is not needed.
    """
    names = list(model.feature_names_in_)
    dmatrix = xgb.DMatrix(np.asarray(X, dtype=float), feature_names=names)
    return model.get_booster().predict(dmatrix, pred_contribs=True)[:, :-1]


# ---------------------------------------------------------------------------
# Train and report
# ---------------------------------------------------------------------------

def score_laps(df: pd.DataFrame, p: np.ndarray, threshold: float) -> dict:
    """Headline numbers of the pit model for modelling rows and their probabilities."""
    y = df["WillPitInN"].to_numpy()
    result = evaluate_binary(y, p, threshold)
    result["races"] = int(df[["Year", "EventName"]].drop_duplicates().shape[0])
    result["stops_flagged"], result["stops"] = stop_recall(df, p, threshold)
    alerts = df["LapsUntilPit"].to_numpy()[p >= threshold]
    result["within_6_laps"] = float(((alerts >= 1) & (alerts <= 6)).mean()) if len(alerts) else 0.0
    result["reliability"] = reliability(y, p)
    from src.config import PIT_BOX_THRESHOLD

    box = p >= PIT_BOX_THRESHOLD
    result["box"] = {
        "alerts": int(box.sum()), "precision": float(y[box].mean()) if box.any() else 0.0,
        "stops_flagged": stop_recall(df, p, PIT_BOX_THRESHOLD)[0],
    }
    return result


def score_season(model: StrategyModel, scores: dict, df: pd.DataFrame, threshold: float) -> dict:
    """All headline numbers for unseen races: pit calls, prediction sets and tyre choice."""
    from src.data.processor import modelling_rows, prepare_X_y

    df = modelling_rows(df)
    X, y, _ = prepare_X_y(df)
    out = predict_with_uncertainty(model.pit, X, alpha=0.10, scores=scores["binary"])
    result = score_laps(df, out["probs"][:, 1], threshold)
    covered = np.array([yi in s for yi, s in zip(y, out["pred_set"])])
    result["coverage_stop"] = float(covered[y == 1].mean())
    result["coverage_no_stop"] = float(covered[y == 0].mean())

    choice = df["NextCompound"].to_numpy()
    stop = (choice > 0) & ~_wet(df)
    if stop.any():
        pred = model.compound.predict_proba(X[stop]).argmax(axis=1) + 1
        result["compound_accuracy"] = float((pred == choice[stop]).mean())
        result["compound_baseline"] = float(pd.Series(choice[stop]).value_counts(normalize=True).max())
    return result


def main() -> None:
    from src.config import PIT_DECISION_THRESHOLD, TEST_YEARS, TRAIN_YEARS
    from src.data.history import load_history, update_history
    from src.monitoring.drift import save_reference_stats
    from src.data.processor import get_feature_columns

    log.info("Training on %s, testing on %s", TRAIN_YEARS, TEST_YEARS)
    update_history(TRAIN_YEARS + TEST_YEARS)
    train = load_history(TRAIN_YEARS)
    model, scores = fit_models(train)
    test = load_history(TEST_YEARS)
    wet = test["WetRace"]
    metrics = {
        "train_years": TRAIN_YEARS,
        "test_years": TEST_YEARS,
        "test": score_season(model, scores, test[~wet], PIT_DECISION_THRESHOLD),
        "test_wet": score_season(model, scores, test[wet], PIT_DECISION_THRESHOLD),
    }
    save_models(model, scores, metrics)
    save_reference_stats(train[get_feature_columns()], os.path.join(_ROOT, "monitoring", "reference_stats.json"))
    for part in ("test", "test_wet"):
        print(part, json.dumps({k: v for k, v in metrics[part].items() if k != "reliability"}, indent=2))


if __name__ == "__main__":
    sys.path.insert(0, _ROOT)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
