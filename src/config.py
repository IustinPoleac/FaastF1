"""Central configuration — all tunable constants live here."""

# ---------------------------------------------------------------------------
# Pit stop prediction
# ---------------------------------------------------------------------------
PIT_WINDOW = 3               # predict pit within next N laps
# From this probability a stop is called likely. Chosen to maximise F1 on 2023 to
# 2025, each season scored by a model of the seasons before it. Only about 1 lap
# in 12 is followed by a stop, so 25% already means three times the normal risk.
PIT_DECISION_THRESHOLD = 0.25
# From this probability the call is "box": more likely than not. In the dry races of
# 2022 to 2026 it was right 54 to 65% of the time, before about a third of the stops.
PIT_BOX_THRESHOLD = 0.50


def pit_call(p: float) -> str:
    """The call shown for a pit probability: "box", "stop likely" or "stay out"."""
    return "box" if p >= PIT_BOX_THRESHOLD else "stop likely" if p >= PIT_DECISION_THRESHOLD else "stay out"

# ---------------------------------------------------------------------------
# Undercut
# ---------------------------------------------------------------------------
UNDERCUT_GAP_S = 2.5     # gap to car ahead (s) below which undercut is viable
UNDERCUT_MIN_LAP = 10    # earliest lap on which an undercut opportunity is flagged

# ---------------------------------------------------------------------------
# Fuel / tyre model
# ---------------------------------------------------------------------------
FUEL_START_KG = 110.0    # estimated fuel at race start (kg)

# ---------------------------------------------------------------------------
# Kalman filter
# ---------------------------------------------------------------------------
KF_CLIFF_THRESHOLD = 0.08  # s/lap step in KF deg rate that signals a cliff

# ---------------------------------------------------------------------------
# Model training splits
# ---------------------------------------------------------------------------
TRAIN_YEARS = [2021, 2022, 2023, 2024, 2025]
TEST_YEARS = [2026]        # never used for fitting, tuning or calibration
