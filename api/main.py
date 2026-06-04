"""
FaastF1 Model Serving API

Endpoints:
    GET  /health          — liveness check + model version hashes
    POST /predict         — single-lap pit stop prediction
    POST /predict/batch   — batch prediction (max 100 laps)

Run locally:
    uvicorn api.main:app --port 8001 --reload

The app container calls this service; Streamlit never imports models directly
in production, which means models can be versioned and swapped independently.
"""

import hashlib
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Resolve project root so `src.*` imports work when launched from /app in Docker
# or from the repo root locally.
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import PIT_DECISION_THRESHOLD
from src.data.processor import get_feature_columns
from src.models.pitstop import (
    BINARY_MODEL_PATH,
    COMPOUND_NAMES,
    MULTI_MODEL_PATH,
    load_binary,
    load_multiclass,
    predict_with_uncertainty,
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")

# ---------------------------------------------------------------------------
# Global model state — loaded once at startup, never reloaded mid-run.
# A restart (docker compose restart api) picks up a newly trained model.
# ---------------------------------------------------------------------------
_binary_model = None
_multi_model = None


@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _binary_model, _multi_model
    try:
        _binary_model = load_binary()
        log.info("Binary model loaded from %s", BINARY_MODEL_PATH)
    except FileNotFoundError as exc:
        log.warning("Binary model unavailable: %s", exc)
    try:
        _multi_model = load_multiclass()
        log.info("Multiclass model loaded from %s", MULTI_MODEL_PATH)
    except FileNotFoundError as exc:
        log.warning("Multiclass model unavailable: %s", exc)
    yield


app = FastAPI(
    title="FaastF1 Pit Stop Prediction API",
    description=(
        "XGBoost-powered pit stop probability and compound recommendation "
        "for F1 race strategy. Models are loaded once at startup; use /health "
        "to verify versions before sending predictions."
    ),
    version="1.0.0",
    lifespan=_lifespan,
)


def _file_hash(path: str) -> Optional[str]:
    """SHA-256 of a file, truncated to 12 hex chars for display."""
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = get_feature_columns()


class LapFeatures(BaseModel):
    """One row of engineered features for a single driver on a single lap."""

    # Tyre state
    TyreAge: float = Field(..., ge=0, description="Laps completed on current tyre set")
    Compound_SOFT: float = Field(0.0, ge=0.0, le=1.0)
    Compound_MEDIUM: float = Field(0.0, ge=0.0, le=1.0)
    Compound_HARD: float = Field(0.0, ge=0.0, le=1.0)
    LapTimeDelta: float = Field(0.0, description="Delta to driver's personal median lap time (s)")
    DegRate: float = Field(0.0, description="Lap-time degradation slope (s/lap)")
    # Kalman-filtered tyre state
    KF_DegRate: float = Field(0.0)
    KF_Residual: float = Field(0.0)
    KF_DegCliff: float = Field(0.0)
    # Race context
    FuelLoad: float = Field(..., ge=0.0, description="Estimated remaining fuel (kg)")
    TrackTemp: float = Field(30.0, ge=-10.0, le=80.0, description="Track surface temperature (°C)")
    LapNumber: int = Field(..., ge=1, le=78)
    Position: int = Field(..., ge=1, le=20)
    CircuitDegMultiplier: float = Field(1.0, ge=0.5, le=2.0)
    # Track conditions
    SafetyCar: float = Field(0.0, ge=0.0, le=1.0)
    VSC: float = Field(0.0, ge=0.0, le=1.0)
    # Strategic gaps (capped at 10 s)
    GapAhead: float = Field(5.0, ge=0.0)
    GapBehind: float = Field(5.0, ge=0.0)
    GapAheadKnown: float = Field(1.0, ge=0.0, le=1.0)
    GapBehindKnown: float = Field(1.0, ge=0.0, le=1.0)
    TeammateAge: float = Field(0.0, ge=0.0)
    UndercutOpportunity: float = Field(0.0, ge=0.0, le=1.0)
    # Stint / pace context (Phase 5 features)
    StintPosition: float = Field(0.0)
    PaceNorm: float = Field(0.0, description="Driver pace z-score vs field this stint")


class PredictionResponse(BaseModel):
    pit_probability: float = Field(description="P(pit in next 3 laps) from binary classifier")
    will_pit: bool = Field(description=f"True if pit_probability >= {PIT_DECISION_THRESHOLD}")
    compound_class: int = Field(description="0=No pit, 1=SOFT, 2=MEDIUM, 3=HARD")
    compound_name: str
    confidence: float = Field(description="Margin between top-1 and top-2 class probabilities")
    prediction_set: list[str] = Field(
        description="Conformal prediction set — all plausible compounds at 90% coverage"
    )


class HealthResponse(BaseModel):
    status: str
    binary_model_loaded: bool
    multi_model_loaded: bool
    binary_model_version: Optional[str] = None
    multi_model_version: Optional[str] = None


# Upper bound on rows per /predict/raw call. The dashboard calls this per driver
# (≤ one race distance of laps), so this is comfortably above real usage while
# still bounding memory/CPU for a single request.
MAX_RAW_ROWS = 2000


class RawPredictRequest(BaseModel):
    """Batch of feature rows for a single model (binary OR multiclass).

    `rows` are keyed by feature name; unknown/missing features default to 0.0,
    matching the in-process feature-prep fill behavior. This endpoint is the
    decoupling seam: the Streamlit dashboard POSTs feature rows here instead of
    importing and running the model itself.
    """

    mode: str = Field("binary", pattern="^(binary|multi|multiclass)$")
    alpha: float = Field(0.10, ge=0.0, le=1.0, description="1 - desired conformal coverage")
    rows: list[dict[str, float]] = Field(default_factory=list)


class RawPredictResponse(BaseModel):
    """Mirror of src.models.pitstop.predict_with_uncertainty's return dict,
    JSON-serialised. The client rebuilds numpy arrays from these lists."""

    mode: str
    probs: list[list[float]]
    pred_class: list[int]
    pred_set: list[list[int]]
    confidence: list[float]
    threshold: float
    n_rows: int
    n_features: int


# ---------------------------------------------------------------------------
# Core prediction logic (shared by single and batch endpoints)
# ---------------------------------------------------------------------------

def _to_array(features: LapFeatures) -> np.ndarray:
    row = {col: getattr(features, col, 0.0) for col in FEATURE_COLUMNS}
    return pd.DataFrame([row])[FEATURE_COLUMNS].values


def _rows_to_matrix(rows: list[dict]) -> np.ndarray:
    """Stack name-keyed feature dicts into the model's column order.

    Missing features default to 0.0; extra keys are dropped. This keeps the
    server authoritative over feature ordering, so the client only has to send
    named values (order on the wire is irrelevant)."""
    return (
        pd.DataFrame(rows)
        .reindex(columns=FEATURE_COLUMNS, fill_value=0.0)
        .fillna(0.0)
        .values
    )


def _run_prediction(features: LapFeatures) -> PredictionResponse:
    X = _to_array(features)

    binary_out = predict_with_uncertainty(_binary_model, X, mode="binary")
    multi_out = predict_with_uncertainty(_multi_model, X, mode="multi")

    pit_prob = float(binary_out["probs"][0, 1])
    compound_class = int(multi_out["pred_class"][0])
    pred_set = [COMPOUND_NAMES.get(i, str(i)) for i in multi_out["pred_set"][0]]

    return PredictionResponse(
        pit_probability=round(pit_prob, 4),
        will_pit=pit_prob >= PIT_DECISION_THRESHOLD,
        compound_class=compound_class,
        compound_name=COMPOUND_NAMES.get(compound_class, "Unknown"),
        confidence=round(float(binary_out["confidence"][0]), 4),
        prediction_set=pred_set,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        binary_model_loaded=_binary_model is not None,
        multi_model_loaded=_multi_model is not None,
        binary_model_version=_file_hash(BINARY_MODEL_PATH),
        multi_model_version=_file_hash(MULTI_MODEL_PATH),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(features: LapFeatures) -> PredictionResponse:
    if _binary_model is None or _multi_model is None:
        raise HTTPException(
            status_code=503,
            detail="One or both models are not loaded. Train them first: python src/models/pitstop.py",
        )
    return _run_prediction(features)


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(feature_list: list[LapFeatures]) -> list[PredictionResponse]:
    if not feature_list:
        return []
    if len(feature_list) > 100:
        raise HTTPException(status_code=400, detail="Batch size must not exceed 100.")
    if _binary_model is None or _multi_model is None:
        raise HTTPException(
            status_code=503,
            detail="One or both models are not loaded. Train them first: python src/models/pitstop.py",
        )
    return [_run_prediction(f) for f in feature_list]


@app.post("/predict/raw", response_model=RawPredictResponse)
def predict_raw(req: RawPredictRequest) -> RawPredictResponse:
    """Low-level batch inference returning the full uncertainty dict.

    Unlike /predict (which fuses binary + multiclass into a strategy verdict),
    this runs ONE model and returns raw class probabilities, conformal
    prediction sets, per-row confidence and the conformal threshold — exactly
    what the dashboard's charts need. It is the seam that lets Streamlit run as
    a pure client of the model service.
    """
    mode = "binary" if req.mode == "binary" else "multi"
    model = _binary_model if mode == "binary" else _multi_model
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"{mode} model is not loaded. Train it first: python src/models/pitstop.py",
        )
    if len(req.rows) > MAX_RAW_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"Row count {len(req.rows)} exceeds limit {MAX_RAW_ROWS}.",
        )
    if not req.rows:
        return RawPredictResponse(
            mode=mode, probs=[], pred_class=[], pred_set=[], confidence=[],
            threshold=0.5, n_rows=0, n_features=len(FEATURE_COLUMNS),
        )

    X = _rows_to_matrix(req.rows)
    out = predict_with_uncertainty(model, X, alpha=req.alpha, mode=mode)
    return RawPredictResponse(
        mode=mode,
        probs=out["probs"].tolist(),
        pred_class=[int(c) for c in out["pred_class"]],
        pred_set=[[int(i) for i in s] for s in out["pred_set"]],
        confidence=[float(c) for c in out["confidence"]],
        threshold=float(out["threshold"]),
        n_rows=int(X.shape[0]),
        n_features=int(X.shape[1]),
    )
