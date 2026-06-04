"""Inference client — the seam that decouples the dashboard from the model.

When ``FAASTF1_API_URL`` is set (as it is in compose.yaml), the dashboard runs
as a pure client: it POSTs feature rows to the FastAPI model service and adapts
the response, never importing or executing the XGBoost model in-process. When
the variable is unset (plain ``streamlit run`` with no API) or the call fails,
``predict_pitstop`` transparently falls back to the in-process model passed by
the caller, so the dashboard always renders.

The return shape is identical to ``src.models.pitstop.predict_with_uncertainty``
— ``{probs, pred_class, pred_set, confidence, threshold}`` — so call sites are a
one-line swap and downstream chart code is untouched.

SHAP explainability is deliberately NOT routed here: it needs the model's tree
internals, which only make sense in-process alongside the model.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

import numpy as np

log = logging.getLogger(__name__)

# Short timeout: this is a localhost/compose-network hop. If the service is slow
# or down we want to fall back to the local model quickly, not hang the UI.
_TIMEOUT_S = 8.0


def api_url() -> str | None:
    """Return the configured model-API base URL, or None for in-process mode."""
    url = os.environ.get("FAASTF1_API_URL", "").strip()
    return url.rstrip("/") or None


def _normalise_mode(mode: str) -> str:
    """The dashboard uses "multiclass"; predict_with_uncertainty and the API
    treat anything other than "binary" as the multiclass model."""
    return "binary" if mode == "binary" else "multi"


def _records(X, feature_cols: list[str]) -> list[dict]:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return [{col: float(v) for col, v in zip(feature_cols, row)} for row in arr]


def _predict_via_api(url: str, X, feature_cols: list[str], *, alpha: float, mode: str) -> dict:
    payload = json.dumps(
        {
            "mode": _normalise_mode(mode),
            "alpha": float(alpha),
            "rows": _records(X, feature_cols),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/predict/raw",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return {
        "probs": np.asarray(body["probs"], dtype=float),
        "pred_class": np.asarray(body["pred_class"], dtype=int),
        "pred_set": body["pred_set"],
        "confidence": np.asarray(body["confidence"], dtype=float),
        "threshold": float(body["threshold"]),
    }


def predict_pitstop(model, X, feature_cols: list[str], *, alpha: float = 0.10, mode: str = "binary") -> dict:
    """Drop-in replacement for ``predict_with_uncertainty(model, X, ...)``.

    Prefers the model API when ``FAASTF1_API_URL`` is set; otherwise (or on any
    API failure) uses the in-process ``model`` the caller already loaded. Always
    returns the same dict shape as ``predict_with_uncertainty``.
    """
    url = api_url()
    if url is not None:
        try:
            return _predict_via_api(url, X, feature_cols, alpha=alpha, mode=mode)
        except (urllib.error.URLError, OSError, TimeoutError, ValueError, KeyError) as exc:
            log.warning("Model API at %s failed (%s); falling back to in-process model", url, exc)

    from src.models.pitstop import predict_with_uncertainty

    return predict_with_uncertainty(model, X, alpha=alpha, mode=mode)


def api_health() -> dict | None:
    """Best-effort GET /health for status display. None if unreachable/unset."""
    url = api_url()
    if url is None:
        return None
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=_TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        log.warning("Model API health check failed at %s (%s)", url, exc)
        return None
