"""
Smoke tests for the FaastF1 ML pipeline and API.

Tests are split into two groups:
  - Always-run: feature engineering, schema, processor constants.
  - Model-dependent (auto-skipped if JSON artifact missing): load + predict.
  - API tests: use FastAPI TestClient with mocked models.
"""

import os

import numpy as np
import pandas as pd
import pytest

from src.data.processor import get_feature_columns
from src.models.pitstop import BINARY_MODEL_PATH, COMPOUND_NAMES, MULTI_MODEL_PATH

# ---------------------------------------------------------------------------
# Always-run: feature schema
# ---------------------------------------------------------------------------

def test_feature_column_count():
    """The model expects exactly 24 engineered features."""
    assert len(get_feature_columns()) == 24


def test_feature_columns_are_unique():
    cols = get_feature_columns()
    assert len(cols) == len(set(cols)), "Duplicate feature column names detected"


def test_compound_names_coverage():
    """COMPOUND_NAMES must map every class index the multiclass model can output."""
    assert set(COMPOUND_NAMES.keys()) == {0, 1, 2, 3}


# ---------------------------------------------------------------------------
# Model-dependent: load and predict
# ---------------------------------------------------------------------------

SKIP_BINARY = pytest.mark.skipif(
    not os.path.exists(BINARY_MODEL_PATH),
    reason="Binary model artifact not found — run `python src/models/pitstop.py` to train.",
)
SKIP_MULTI = pytest.mark.skipif(
    not os.path.exists(MULTI_MODEL_PATH),
    reason="Multiclass model artifact not found — run `python src/models/pitstop.py` to train.",
)


def _dummy_X(n_rows: int = 5) -> np.ndarray:
    """Realistic dummy feature matrix for smoke predictions."""
    rng = np.random.default_rng(seed=0)
    cols = get_feature_columns()
    data = {
        "TyreAge": rng.integers(1, 30, n_rows).astype(float),
        "Compound_SOFT": np.zeros(n_rows),
        "Compound_MEDIUM": np.ones(n_rows),
        "Compound_HARD": np.zeros(n_rows),
        "LapTimeDelta": rng.uniform(-1.0, 2.0, n_rows),
        "DegRate": rng.uniform(0.0, 0.3, n_rows),
        "KF_DegRate": rng.uniform(0.0, 0.3, n_rows),
        "KF_Residual": rng.uniform(-0.5, 0.5, n_rows),
        "KF_DegCliff": np.zeros(n_rows),
        "FuelLoad": rng.uniform(20.0, 110.0, n_rows),
        "TrackTemp": rng.uniform(25.0, 55.0, n_rows),
        "LapNumber": rng.integers(1, 60, n_rows).astype(float),
        "Position": rng.integers(1, 20, n_rows).astype(float),
        "CircuitDegMultiplier": np.ones(n_rows),
        "SafetyCar": np.zeros(n_rows),
        "VSC": np.zeros(n_rows),
        "GapAhead": rng.uniform(0.5, 10.0, n_rows),
        "GapBehind": rng.uniform(0.5, 10.0, n_rows),
        "GapAheadKnown": np.ones(n_rows),
        "GapBehindKnown": np.ones(n_rows),
        "TeammateAge": rng.integers(0, 25, n_rows).astype(float),
        "UndercutOpportunity": np.zeros(n_rows),
        "StintPosition": rng.uniform(0.0, 1.0, n_rows),
        "PaceNorm": rng.uniform(-2.0, 2.0, n_rows),
    }
    return pd.DataFrame(data)[cols].values


@SKIP_BINARY
def test_binary_model_loads():
    from src.models.pitstop import load_binary
    import xgboost as xgb

    model = load_binary()
    assert isinstance(model, xgb.XGBClassifier)


@SKIP_BINARY
def test_binary_predict_shape():
    from src.models.pitstop import load_binary

    model = load_binary()
    X = _dummy_X(5)
    probs = model.predict_proba(X)
    assert probs.shape == (5, 2), f"Expected (5,2) probabilities, got {probs.shape}"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


@SKIP_MULTI
def test_multiclass_predict_shape():
    from src.models.pitstop import load_multiclass

    model = load_multiclass()
    X = _dummy_X(5)
    probs = model.predict_proba(X)
    assert probs.shape[0] == 5
    assert probs.shape[1] >= 2, f"Expected at least 2 compound classes, got {probs.shape[1]}"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


@SKIP_BINARY
@SKIP_MULTI
def test_predict_with_uncertainty_structure():
    from src.models.pitstop import load_binary, predict_with_uncertainty

    model = load_binary()
    X = _dummy_X(3)
    result = predict_with_uncertainty(model, X, mode="binary")

    assert "probs" in result
    assert "pred_class" in result
    assert "confidence" in result
    assert "pred_set" in result
    assert len(result["pred_set"]) == 3


# ---------------------------------------------------------------------------
# Monitoring: drift module
# ---------------------------------------------------------------------------

def test_save_and_load_reference_stats(tmp_path):
    from src.monitoring.drift import save_reference_stats, compute_drift_report

    rng = np.random.default_rng(42)
    cols = get_feature_columns()
    df = pd.DataFrame(rng.normal(size=(200, len(cols))), columns=cols)

    ref_path = str(tmp_path / "reference_stats.json")
    save_reference_stats(df, ref_path)
    assert os.path.exists(ref_path)

    report = compute_drift_report(df, ref_path)
    assert report["overall_status"] == "ok"
    assert report["n_features_checked"] == len(cols)


def test_drift_detection_detects_shift(tmp_path):
    """A distribution that has shifted significantly should trigger an alert."""
    from src.monitoring.drift import save_reference_stats, compute_drift_report

    rng = np.random.default_rng(0)
    cols = get_feature_columns()

    train_df = pd.DataFrame(rng.normal(loc=0.0, scale=1.0, size=(500, len(cols))), columns=cols)
    ref_path = str(tmp_path / "reference_stats.json")
    save_reference_stats(train_df, ref_path)

    # Shift every feature mean by 5 standard deviations — should trigger PSI alert
    shifted_df = pd.DataFrame(rng.normal(loc=5.0, scale=1.0, size=(200, len(cols))), columns=cols)
    report = compute_drift_report(shifted_df, ref_path)

    assert report["overall_status"] == "alert"
    assert len(report["alerted_features"]) > 0


def test_drift_missing_reference_raises(tmp_path):
    from src.monitoring.drift import compute_drift_report

    df = pd.DataFrame({"TyreAge": [1, 2, 3]})
    with pytest.raises(FileNotFoundError):
        compute_drift_report(df, str(tmp_path / "nonexistent.json"))


# ---------------------------------------------------------------------------
# API: TestClient (models mocked so no artifacts needed)
# ---------------------------------------------------------------------------

@pytest.fixture()
def api_client(monkeypatch):
    """FastAPI TestClient with models replaced by lightweight mocks."""
    import api.main as api_module

    class _FakeModel:
        def predict_proba(self, X):
            n = len(X)
            return np.tile([0.3, 0.7], (n, 1))

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    fake = _FakeModel()
    monkeypatch.setattr(api_module, "_binary_model", fake)
    monkeypatch.setattr(api_module, "_multi_model", fake)

    # predict_with_uncertainty needs to handle a 2-class fake model gracefully
    def _fake_uncertainty(model, X, alpha=0.10, mode="binary"):
        n = len(X)
        probs = model.predict_proba(X)
        n_classes = probs.shape[1]
        return {
            "probs": probs,
            "pred_class": np.argmax(probs, axis=1),
            "pred_set": [[1] for _ in range(n)],
            "confidence": np.full(n, 0.4),
            "threshold": 0.5,
        }

    monkeypatch.setattr(api_module, "predict_with_uncertainty", _fake_uncertainty)

    from fastapi.testclient import TestClient
    return TestClient(api_module.app)


def test_api_health(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["binary_model_loaded"] is True
    assert body["multi_model_loaded"] is True


def test_api_predict_single(api_client):
    payload = {
        "TyreAge": 15,
        "FuelLoad": 60.0,
        "LapNumber": 30,
        "Position": 5,
    }
    resp = api_client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert "pit_probability" in body
    assert "will_pit" in body
    assert 0.0 <= body["pit_probability"] <= 1.0


def test_api_predict_batch(api_client):
    payload = [
        {"TyreAge": 10, "FuelLoad": 80.0, "LapNumber": 20, "Position": 3},
        {"TyreAge": 25, "FuelLoad": 40.0, "LapNumber": 45, "Position": 8},
    ]
    resp = api_client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    assert len(resp.json()) == 2


def test_api_predict_no_models_returns_503():
    """Without mocking, models are None → 503."""
    import api.main as api_module
    from fastapi.testclient import TestClient
    import importlib

    # Fresh import state: models are None
    original_binary = api_module._binary_model
    original_multi = api_module._multi_model
    api_module._binary_model = None
    api_module._multi_model = None

    client = TestClient(api_module.app, raise_server_exceptions=False)
    resp = client.post("/predict", json={"TyreAge": 10, "FuelLoad": 80.0, "LapNumber": 20, "Position": 3})
    assert resp.status_code == 503

    # Restore
    api_module._binary_model = original_binary
    api_module._multi_model = original_multi


def test_api_batch_too_large(api_client):
    payload = [{"TyreAge": i, "FuelLoad": 50.0, "LapNumber": 20, "Position": 5} for i in range(101)]
    resp = api_client.post("/predict/batch", json=payload)
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# API: /predict/raw (the dashboard-decoupling endpoint)
# ---------------------------------------------------------------------------

def test_api_predict_raw_binary(api_client):
    rows = [{"TyreAge": 15, "FuelLoad": 60.0, "LapNumber": 30, "Position": 5},
            {"TyreAge": 5, "FuelLoad": 95.0, "LapNumber": 8, "Position": 2}]
    resp = api_client.post("/predict/raw", json={"mode": "binary", "alpha": 0.1, "rows": rows})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "binary"
    assert body["n_rows"] == 2
    assert body["n_features"] == len(get_feature_columns())
    assert len(body["probs"]) == 2 and len(body["pred_class"]) == 2
    assert len(body["confidence"]) == 2 and len(body["pred_set"]) == 2
    assert isinstance(body["threshold"], float)


def test_api_predict_raw_multiclass(api_client):
    rows = [{"TyreAge": 20, "FuelLoad": 40.0, "LapNumber": 45, "Position": 8}]
    resp = api_client.post("/predict/raw", json={"mode": "multiclass", "rows": rows})
    assert resp.status_code == 200
    assert resp.json()["mode"] == "multi"


def test_api_predict_raw_empty(api_client):
    resp = api_client.post("/predict/raw", json={"mode": "binary", "rows": []})
    assert resp.status_code == 200
    assert resp.json()["n_rows"] == 0


def test_api_predict_raw_too_large(api_client):
    rows = [{"TyreAge": 1, "FuelLoad": 50.0, "LapNumber": 20, "Position": 5}] * 2001
    resp = api_client.post("/predict/raw", json={"mode": "binary", "rows": rows})
    assert resp.status_code == 400


def test_api_predict_raw_bad_mode(api_client):
    resp = api_client.post("/predict/raw", json={"mode": "quadratic", "rows": []})
    assert resp.status_code == 422  # pydantic pattern rejects unknown mode


# ---------------------------------------------------------------------------
# Dashboard inference client (no Streamlit import — safe in lean CI)
# ---------------------------------------------------------------------------

class _FakeBinaryModel:
    def predict_proba(self, X):
        return np.tile([0.4, 0.6], (len(X), 1))


def test_predict_pitstop_local_when_no_api(monkeypatch):
    """With FAASTF1_API_URL unset, inference uses the passed-in model."""
    monkeypatch.delenv("FAASTF1_API_URL", raising=False)
    from src.app.dashboard.inference import predict_pitstop, api_url

    assert api_url() is None
    cols = get_feature_columns()
    X = np.zeros((3, len(cols)))
    r = predict_pitstop(_FakeBinaryModel(), X, cols, alpha=0.1, mode="binary")
    assert r["probs"].shape == (3, 2)
    assert len(r["confidence"]) == 3


def test_predict_pitstop_falls_back_when_api_unreachable(monkeypatch):
    """A configured-but-dead API must fall back to the local model, not raise."""
    monkeypatch.setenv("FAASTF1_API_URL", "http://127.0.0.1:59999")
    from src.app.dashboard.inference import predict_pitstop, api_url

    assert api_url() == "http://127.0.0.1:59999"
    cols = get_feature_columns()
    X = np.zeros((2, len(cols)))
    r = predict_pitstop(_FakeBinaryModel(), X, cols, alpha=0.1, mode="binary")
    assert r["probs"].shape == (2, 2)
