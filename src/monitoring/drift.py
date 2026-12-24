"""
Feature drift monitoring using Population Stability Index (PSI).

Workflow:
  1. After training, call save_reference_stats(train_df, "monitoring/reference_stats.json")
  2. After each new race loads, call compute_drift_report(...) and check overall_status.
  3. If status == "alert", automated retraining should be triggered.

PSI thresholds (industry standard):
  < 0.10  — stable, no action needed
  0.10–0.25 — moderate drift, monitor closely
  > 0.25  — significant drift, retrain
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PSI_WARN = 0.10
PSI_ALERT = 0.25
N_BINS = 10


def _psi(ref_counts: np.ndarray, current_series: pd.Series, bin_edges: list[float]) -> float:
    """Population Stability Index between reference bucket distribution and current data."""
    edges = list(bin_edges)
    edges[0] = -np.inf
    edges[-1] = np.inf

    actual_counts, _ = np.histogram(current_series.dropna(), bins=edges)

    eps = 1e-4  # an empty bin should not decide the result on its own
    e = ref_counts / (ref_counts.sum() + eps)
    a = actual_counts / (actual_counts.sum() + eps)
    e = np.clip(e, eps, None)
    a = np.clip(a, eps, None)

    return float(np.sum((a - e) * np.log(a / e)))


def save_reference_stats(df: pd.DataFrame, path: str) -> None:
    """Persist per-feature distribution statistics from the training set.

    This JSON file is the baseline for all future drift comparisons. Call once
    at the end of the training pipeline before saving the model artifact.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_samples": int(len(df)),
        "features": {},
    }

    for col in df.select_dtypes(include=[np.number]).columns:
        series = df[col].dropna()
        if len(series) < N_BINS:
            continue
        # Quantile bins: equal-width bins put nearly every lap of a skewed feature
        # into one bucket and then miss real shifts.
        edges = np.unique(np.quantile(series, np.linspace(0, 1, N_BINS + 1)))
        if len(edges) < 3:
            edges = np.linspace(series.min(), series.min() + max(float(np.ptp(series)), 1.0), 3)
        counts, edges = np.histogram(series, bins=edges)
        payload["features"][col] = {
            "mean": float(series.mean()),
            "std": float(series.std()),
            "min": float(series.min()),
            "max": float(series.max()),
            "p25": float(series.quantile(0.25)),
            "p50": float(series.quantile(0.50)),
            "p75": float(series.quantile(0.75)),
            "bin_edges": edges.tolist(),
            "bin_counts": counts.tolist(),
            "n_samples": int(len(series)),
        }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    log.info("Reference stats saved → %s  (%d features)", path, len(payload["features"]))


def compute_drift_report(current_df: pd.DataFrame, reference_path: str) -> dict:
    """Compare current race data distributions against the saved reference stats.

    Returns a report dict suitable for logging, uploading as a CI artifact,
    or passing to generate_markdown_report().
    """
    if not os.path.exists(reference_path):
        raise FileNotFoundError(
            f"Reference stats not found at {reference_path}. "
            "Call save_reference_stats() at the end of your training pipeline first."
        )

    with open(reference_path, encoding="utf-8") as f:
        reference = json.load(f)

    feature_reports: dict = {}
    alerted: list[str] = []

    for col, ref in reference["features"].items():
        if col not in current_df.columns:
            log.debug("Feature '%s' in reference but absent from current data — skipped", col)
            continue

        series = current_df[col].dropna()
        if len(series) < 2:
            continue

        psi_val = _psi(
            np.array(ref["bin_counts"]),
            series,
            ref["bin_edges"],
        )

        if psi_val >= PSI_ALERT:
            status = "alert"
            alerted.append(col)
        elif psi_val >= PSI_WARN:
            status = "warn"
        else:
            status = "ok"

        feature_reports[col] = {
            "psi": round(psi_val, 4),
            "status": status,
            "current_mean": round(float(series.mean()), 4),
            "reference_mean": round(ref["mean"], 4),
            "current_std": round(float(series.std()), 4),
            "reference_std": round(ref["std"], 4),
            "n_current": int(len(series)),
            "n_reference": int(ref["n_samples"]),
        }

    if any(v["status"] == "alert" for v in feature_reports.values()):
        overall = "alert"
    elif any(v["status"] == "warn" for v in feature_reports.values()):
        overall = "warn"
    else:
        overall = "ok"

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_generated_at": reference.get("generated_at"),
        "overall_status": overall,
        "alerted_features": alerted,
        "n_features_checked": len(feature_reports),
        "features": feature_reports,
    }


def generate_markdown_report(report: dict, output_path: str) -> None:
    """Write a human-readable markdown drift report to disk."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    icons = {"ok": "✅", "warn": "⚠️", "alert": "🚨"}

    lines = [
        "# FaastF1 Feature Drift Report",
        "",
        f"- **Generated:** {report['generated_at']}",
        f"- **Reference baseline:** {report.get('reference_generated_at', 'unknown')}",
        f"- **Features checked:** {report['n_features_checked']}",
        "",
        f"## Overall: {icons.get(report['overall_status'], '')} {report['overall_status'].upper()}",
        "",
    ]

    if report["alerted_features"]:
        lines += [
            f"**{len(report['alerted_features'])} feature(s) moved a lot (PSI > {PSI_ALERT}):**",
            "",
        ]
        for feat in report["alerted_features"]:
            lines.append(f"- `{feat}`")
        lines.append("")

    lines += [
        "## Per-feature breakdown",
        "",
        "| Feature | PSI | Status | Curr mean | Ref mean | Curr std | Ref std | N curr | N ref |",
        "|---------|-----|--------|-----------|----------|----------|---------|--------|-------|",
    ]

    for feat, s in sorted(report["features"].items(), key=lambda x: -x[1]["psi"]):
        icon = icons.get(s["status"], "")
        lines.append(
            f"| `{feat}` | {s['psi']:.4f} | {icon} {s['status']} "
            f"| {s['current_mean']:.3f} | {s['reference_mean']:.3f} "
            f"| {s['current_std']:.3f} | {s['reference_std']:.3f} "
            f"| {s['n_current']} | {s['n_reference']} |"
        )

    lines += [
        "",
        "---",
        f"PSI: < {PSI_WARN} stable · {PSI_WARN}–{PSI_ALERT} moderate drift · > {PSI_ALERT} significant drift (retrain)",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    log.info("Drift report written → %s (status=%s)", output_path, report["overall_status"])
