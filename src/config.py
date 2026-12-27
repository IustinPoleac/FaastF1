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
# Strategic labeling thresholds
# ---------------------------------------------------------------------------
UNDERCUT_GAP_S = 2.5     # gap to car ahead (s) below which undercut is viable
UNDERCUT_MIN_LAP = 10    # earliest lap on which an undercut opportunity is flagged
PRESSURE_GAP_S = 1.5     # gap from car behind (s) that signals under-pressure
DEG_CLIFF_MULT = 2.0     # deg rate multiple of compound median that flags a cliff
OVERCUT_GAP_JUMP_S = 15  # gap-ahead jump (s) that indicates a rival has pitted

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

# ---------------------------------------------------------------------------
# Circuit tyre-wear multipliers, relative to 1.0. These are hand-set estimates
# used only for stint-length hints in the interface; the models do not use them.
# ---------------------------------------------------------------------------
CIRCUIT_DEG_MULTIPLIERS: dict[str, float] = {
    "Bahrain Grand Prix": 1.35,
    "Saudi Arabian Grand Prix": 0.90,
    "Australian Grand Prix": 1.00,
    "Japanese Grand Prix": 1.10,
    "Chinese Grand Prix": 1.05,
    "Miami Grand Prix": 1.15,
    "Emilia Romagna Grand Prix": 0.95,
    "Monaco Grand Prix": 0.60,
    "Canadian Grand Prix": 0.85,
    "Spanish Grand Prix": 1.20,
    "Austrian Grand Prix": 1.10,
    "British Grand Prix": 1.25,
    "Hungarian Grand Prix": 1.15,
    "Belgian Grand Prix": 0.90,
    "Dutch Grand Prix": 1.30,
    "Italian Grand Prix": 0.80,
    "Azerbaijan Grand Prix": 0.70,
    "Singapore Grand Prix": 0.75,
    "United States Grand Prix": 1.20,
    "Mexico City Grand Prix": 0.85,
    "São Paulo Grand Prix": 1.10,
    "Las Vegas Grand Prix": 0.80,
    "Qatar Grand Prix": 1.40,
    "Abu Dhabi Grand Prix": 1.00,
}

# Rough maximum useful stint per compound at a circuit multiplier of 1.0.
COMPOUND_MAX_STINT_LAPS: dict[str, int] = {
    "SOFT": 22, "MEDIUM": 35, "HARD": 50, "INTERMEDIATE": 40, "WET": 30,
}
