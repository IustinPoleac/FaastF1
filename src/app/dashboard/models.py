"""Cached model loaders, feature validation, ensemble utilities."""

from __future__ import annotations

import logging

import numpy as np
import streamlit as st

log = logging.getLogger(__name__)

# Maximum viable stint length per compound before cliff (at circuit_mult = 1.0).
# Adjusted by circuit_multiplier at runtime: high-deg circuits shorten viable stints.
COMPOUND_MAX_STINT_LAPS: dict[str, int] = {
    "SOFT": 22,
    "MEDIUM": 35,
    "HARD": 50,
    "INTERMEDIATE": 40,
    "WET": 30,
}


@st.cache_resource(show_spinner=False)
def load_xgb_binary():
    try:
        from src.models.pitstop import load_binary
        return load_binary()
    except Exception as e:
        log.warning("XGB binary load failed: %s", e)
        return None


@st.cache_resource(show_spinner=False)
def load_xgb_multi():
    try:
        from src.models.pitstop import load_multiclass
        return load_multiclass()
    except Exception as e:
        log.warning("XGB multiclass load failed: %s", e)
        return None


@st.cache_resource(show_spinner=False)
def load_bilstm(n_features: int):
    try:
        from src.models.pitstop_lstm import load as _load
        return _load(n_features)
    except Exception as e:
        log.warning("BiLSTM load failed: %s", e)
        return None


def align_X_to_model(
    model, X: np.ndarray, feature_cols: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Subset (and reorder) X columns to exactly what the model was trained on.

    If the model has no feature_names_in_ attribute, X is returned as-is.
    Extra features added after training are silently dropped; features that
    are genuinely missing raise ValueError so the caller can surface a
    meaningful message rather than an opaque XGBoost crash.
    """
    expected_names = getattr(model, "feature_names_in_", None)
    if expected_names is None:
        return X, feature_cols

    col_index = {name: i for i, name in enumerate(feature_cols)}
    missing = [f for f in expected_names if f not in col_index]
    if missing:
        raise ValueError(
            f"Model requires features not present in current session: {missing}. "
            "Retrain with: python src/models/pitstop.py"
        )

    keep_indices = [col_index[f] for f in expected_names]
    return X[:, keep_indices], list(expected_names)


def filter_viable_compounds(
    pred_compound: str,
    laps_remaining: int,
    circuit_multiplier: float = 1.0,
) -> tuple[str, bool]:
    """Check whether the recommended compound can physically last the remaining race distance.

    Returns (compound, is_viable). High-deg circuits (multiplier > 1) shorten
    the usable stint window proportionally.
    """
    max_laps = COMPOUND_MAX_STINT_LAPS.get(pred_compound.upper(), 30)
    # Higher circuit multiplier = more aggressive deg = fewer viable laps
    adjusted_max = int(max_laps / max(circuit_multiplier, 0.5))
    return pred_compound, laps_remaining <= adjusted_max


def ensemble_predict(
    xgb_prob: "float | np.ndarray",
    lstm_prob: "float | np.ndarray",
    weight_xgb: float = 0.55,
    weight_lstm: float = 0.45,
) -> dict:
    """Blend XGBoost and BiLSTM pit probabilities into a single ensemble signal.

    BiLSTM produces fewer samples (sequence windowing removes early laps), so
    the arrays are right-aligned before blending. Agreement score [0, 1] where
    1 = both models fully agree, 0 = maximum disagreement — low agreement is
    itself a signal (the race situation may be novel/unusual).
    """
    xgb_arr = np.atleast_1d(np.asarray(xgb_prob, dtype=float))
    lstm_arr = np.atleast_1d(np.asarray(lstm_prob, dtype=float))
    n = min(len(xgb_arr), len(lstm_arr))
    xgb_arr, lstm_arr = xgb_arr[-n:], lstm_arr[-n:]
    ensemble = weight_xgb * xgb_arr + weight_lstm * lstm_arr
    agreement = 1.0 - np.abs(xgb_arr - lstm_arr)
    return {
        "ensemble_prob": ensemble,
        "xgb_prob": xgb_arr,
        "lstm_prob": lstm_arr,
        "agreement_score": agreement,
        "flag_review": agreement < 0.4,
    }


def validate_feature_alignment(model, feature_cols: list[str]) -> tuple[bool, str]:
    """Compare model.feature_names_in_ against the current feature set.

    Returns (ok, message). Extra features in the session are acceptable
    (they will be dropped by align_X_to_model); only missing features are
    flagged as an error.
    """
    expected_names = getattr(model, "feature_names_in_", None)
    if expected_names is not None:
        current_set = set(feature_cols)
        missing = [f for f in expected_names if f not in current_set]
        if missing:
            return False, (
                f"Model needs features absent from session: {sorted(missing)}. "
                "Retrain with: python src/models/pitstop.py"
            )
    return True, ""
