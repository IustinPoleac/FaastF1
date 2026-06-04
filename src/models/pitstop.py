"""
Pit stop prediction models — Stage 1: XGBoost.

Supports two modes:
  - binary:     WillPitInN (0/1) — will driver pit in next 3 laps?
  - multiclass: NextCompound (0=no pit, 1=SOFT, 2=MEDIUM, 3=HARD) — compound recommendation
"""

import logging
import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
# NOTE: `shap` is imported lazily inside get_shap_values(), not at module level.
# It is a heavy, explainability-only dependency absent from requirements-test.txt,
# so a top-level import would break the lean CI test job (and the model API) at
# import time even though neither trains, loads, nor predicts with SHAP.

log = logging.getLogger(__name__)
from sklearn.metrics import (
    classification_report,
    f1_score,
    accuracy_score,
)
from sklearn.preprocessing import StandardScaler

_HERE = os.path.dirname(__file__)
# Native XGBoost JSON is the canonical, safe-to-load format (no pickle/code-exec
# on load). The legacy .pkl paths are kept only as a read fallback so existing
# deployments keep working until they run `migrate_pickles_to_json()`.
BINARY_MODEL_PATH      = os.path.join(_HERE, "xgb_binary.json")
MULTI_MODEL_PATH       = os.path.join(_HERE, "xgb_multiclass.json")
BINARY_MODEL_PKL_PATH  = os.path.join(_HERE, "xgb_binary.pkl")
MULTI_MODEL_PKL_PATH   = os.path.join(_HERE, "xgb_multiclass.pkl")
# Separate files so calibrating one model never overwrites the other's scores.
CONFORMAL_BINARY_PATH = os.path.join(os.path.dirname(__file__), "conformal_binary.npy")
CONFORMAL_MULTI_PATH  = os.path.join(os.path.dirname(__file__), "conformal_multi.npy")

COMPOUND_NAMES = {0: "No pit", 1: "SOFT", 2: "MEDIUM", 3: "HARD"}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_binary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
) -> xgb.XGBClassifier:
    """Train binary pit/no-pit classifier."""
    pos = y_train.sum()
    neg = len(y_train) - pos
    scale_pos_weight = neg / pos if pos > 0 else 1.0

    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    )
    X_df = pd.DataFrame(X_train, columns=feature_names)
    model.fit(X_df, y_train, verbose=False)
    return model


def train_multiclass(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    n_classes: int = 4,
) -> xgb.XGBClassifier:
    """Train compound recommendation classifier.

    Classes: 0=no pit, 1=SOFT, 2=MEDIUM, 3=HARD
    """
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42,
    )
    X_df = pd.DataFrame(X_train, columns=feature_names)
    model.fit(X_df, y_train, verbose=False)
    return model


# ---------------------------------------------------------------------------
# Conformal prediction (split conformal, classification)
# ---------------------------------------------------------------------------

def calibrate_conformal(
    model: xgb.XGBClassifier,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    mode: str = "binary",
) -> np.ndarray:
    """
    Compute nonconformity scores on a calibration set.
    Score = 1 - P(true class).  Lower = more conforming.
    """
    probs = model.predict_proba(X_cal)
    scores = 1.0 - probs[np.arange(len(y_cal)), y_cal.astype(int)]
    path = CONFORMAL_BINARY_PATH if mode == "binary" else CONFORMAL_MULTI_PATH
    np.save(path, scores)
    return scores


def predict_with_uncertainty(
    model: xgb.XGBClassifier,
    X: np.ndarray,
    alpha: float = 0.10,
    mode: str = "binary",
) -> dict:
    """
    Return predictions + conformal prediction sets at (1-alpha) coverage.

    Returns:
        probs         - class probabilities, shape (N, n_classes)
        pred_class    - argmax class
        pred_set      - list of sets of plausible classes per sample
        confidence    - 1 - entropy(probs) normalized, shape (N,)
        threshold     - conformal threshold used
    """
    probs = model.predict_proba(X)
    pred_class = np.argmax(probs, axis=1)

    # Load calibration scores for the correct mode (binary vs multiclass are separate files).
    threshold = 0.5  # fallback
    conformal_path = CONFORMAL_BINARY_PATH if mode == "binary" else CONFORMAL_MULTI_PATH
    if os.path.exists(conformal_path):
        cal_scores = np.load(conformal_path)
        threshold = float(np.quantile(cal_scores, 1.0 - alpha))

    # Prediction set: include all classes where p(class) >= 1 - threshold
    pred_sets = []
    for prob_row in probs:
        pred_sets.append([i for i, p in enumerate(prob_row) if p >= 1.0 - threshold])

    # Confidence: margin between top-1 and top-2 probability
    sorted_probs = np.sort(probs, axis=1)[:, ::-1]
    if probs.shape[1] >= 2:
        confidence = sorted_probs[:, 0] - sorted_probs[:, 1]
    else:
        confidence = sorted_probs[:, 0]

    return {
        "probs": probs,
        "pred_class": pred_class,
        "pred_set": pred_sets,
        "confidence": confidence,
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_binary(model: xgb.XGBClassifier, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    f1 = f1_score(y_test, y_pred)
    print(classification_report(y_test, y_pred))
    return {"f1": f1, "y_prob": y_prob, "y_pred": y_pred}


def evaluate_multiclass(model: xgb.XGBClassifier, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    present = sorted(set(y_test.tolist()) | set(y_pred.tolist()))
    names = [COMPOUND_NAMES.get(int(i), str(i)) for i in present]
    print(classification_report(y_test, y_pred, labels=present, target_names=names, zero_division=0))
    return {"accuracy": acc, "f1_macro": f1_macro, "y_pred": y_pred}


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_binary(model: xgb.XGBClassifier) -> None:
    model.save_model(BINARY_MODEL_PATH)
    log.info("Binary model saved -> %s", BINARY_MODEL_PATH)


def save_multiclass(model: xgb.XGBClassifier) -> None:
    model.save_model(MULTI_MODEL_PATH)
    log.info("Multiclass model saved -> %s", MULTI_MODEL_PATH)


def _load_xgb(json_path: str, pkl_path: str) -> xgb.XGBClassifier:
    """Load an XGBoost classifier, preferring the safe native JSON format.

    Falls back to the legacy pickle ONLY if no JSON exists, emitting a loud
    warning — pickle deserialization can execute arbitrary code, so a tampered
    .pkl is an RCE vector. Run `migrate_pickles_to_json()` to remove the
    fallback. Raises FileNotFoundError if neither artifact is present.
    """
    if os.path.exists(json_path):
        model = xgb.XGBClassifier()
        model.load_model(json_path)
        return model
    if os.path.exists(pkl_path):
        log.warning(
            "Loading model from legacy pickle %s — this executes code on load. "
            "Run src/models/pitstop.py migrate to convert to safe JSON format.",
            pkl_path,
        )
        return joblib.load(pkl_path)
    raise FileNotFoundError(
        f"No model artifact found at {json_path} or {pkl_path}. "
        "Train with: python src/models/pitstop.py"
    )


def load_binary() -> xgb.XGBClassifier:
    return _load_xgb(BINARY_MODEL_PATH, BINARY_MODEL_PKL_PATH)


def load_multiclass() -> xgb.XGBClassifier:
    return _load_xgb(MULTI_MODEL_PATH, MULTI_MODEL_PKL_PATH)


def migrate_pickles_to_json() -> None:
    """One-time migration: convert legacy .pkl models to native .json.

    Loads each legacy pickle (trusting it once) and re-saves it in the safe
    native format, then the .pkl files can be deleted. Run this once on a
    machine where the existing pickles are known-good.
    """
    for pkl_path, json_path, saver in (
        (BINARY_MODEL_PKL_PATH, BINARY_MODEL_PATH, "binary"),
        (MULTI_MODEL_PKL_PATH, MULTI_MODEL_PATH, "multiclass"),
    ):
        if not os.path.exists(pkl_path):
            log.info("No legacy pickle at %s — skipping", pkl_path)
            continue
        model = joblib.load(pkl_path)
        model.save_model(json_path)
        log.info("Migrated %s -> %s (you can now delete %s)", pkl_path, json_path, pkl_path)


# kept for dashboard backward compat
def load():
    return load_binary(), None


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------

def get_shap_values(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
    import shap  # lazy: explainability-only dep, kept out of the import path
    explainer = shap.TreeExplainer(model)
    return explainer.shap_values(X)


# ---------------------------------------------------------------------------
# Entry point: train both models
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    logging.basicConfig(level=logging.INFO)

    # `python src/models/pitstop.py migrate` converts legacy pickles to JSON
    # without retraining (no data/network needed).
    if len(sys.argv) > 1 and sys.argv[1] == "migrate":
        migrate_pickles_to_json()
        sys.exit(0)

    from src.data.fetcher import load_multiple_races
    from src.data.processor import build_feature_matrix, prepare_X_y, prepare_X_y_multiclass
    from src.config import CONFORMAL_CAL_FRAC, TRAIN_YEARS, TEST_YEARS
    from sklearn.model_selection import train_test_split

    log.info("Loading %s training races...", TRAIN_YEARS)
    train_laps = load_multiple_races(years=TRAIN_YEARS)
    train_df = build_feature_matrix(train_laps)

    log.info("Loading %s test races...", TEST_YEARS)
    test_laps = load_multiple_races(years=TEST_YEARS)
    test_df = build_feature_matrix(test_laps)

    X_train, y_bin_train, feature_cols = prepare_X_y(train_df)
    X_test, y_bin_test, _ = prepare_X_y(test_df)
    _, y_multi_train, _ = prepare_X_y_multiclass(train_df)
    _, y_multi_test, _ = prepare_X_y_multiclass(test_df)

    X_tr, X_cal, y_bin_tr, y_bin_cal = train_test_split(
        X_train, y_bin_train, test_size=CONFORMAL_CAL_FRAC, random_state=42
    )
    # Same random_state ⇒ identical split, so X_cal lines up row-for-row with
    # y_multi_cal. We need y_multi_cal to calibrate the multiclass conformal
    # scores (previously discarded, which left conformal_multi.npy ungenerated).
    _, _, y_multi_tr, y_multi_cal = train_test_split(
        X_train, y_multi_train, test_size=CONFORMAL_CAL_FRAC, random_state=42
    )

    log.info("=== Binary model ===")
    binary_model = train_binary(X_tr, y_bin_tr, feature_cols)
    calibrate_conformal(binary_model, X_cal, y_bin_cal, mode="binary")
    log.info("Binary test results:")
    evaluate_binary(binary_model, X_test, y_bin_test)
    save_binary(binary_model)

    log.info("=== Multiclass model ===")
    multi_model = train_multiclass(X_tr, y_multi_tr, feature_cols)
    calibrate_conformal(multi_model, X_cal, y_multi_cal, mode="multi")
    log.info("Multiclass test results:")
    evaluate_multiclass(multi_model, X_test, y_multi_test)
    save_multiclass(multi_model)
