"""Central configuration — all tunable constants live here."""

# ---------------------------------------------------------------------------
# Pit stop prediction
# ---------------------------------------------------------------------------
PIT_WINDOW = 3               # predict pit within next N laps
SHAP_SAMPLE_SIZE = 300       # max rows sampled for SHAP explanations
PIT_DECISION_THRESHOLD = 0.75  # probability above which "PIT NOW" is signalled

# ---------------------------------------------------------------------------
# Strategic labeling thresholds
# ---------------------------------------------------------------------------
UNDERCUT_GAP_S = 2.5     # gap to car ahead (s) below which undercut is viable
UNDERCUT_MIN_LAP = 10    # earliest lap on which an undercut opportunity is flagged
PRESSURE_GAP_S = 1.5     # gap from car behind (s) that signals under-pressure
DEG_CLIFF_MULT = 2.0     # deg rate multiple of compound median that flags a cliff
OVERCUT_GAP_JUMP_S = 20  # gap-ahead jump (s) that indicates a rival has pitted

# ---------------------------------------------------------------------------
# Fuel / tyre model
# ---------------------------------------------------------------------------
FUEL_START_KG = 110.0    # estimated fuel at race start (kg)
FUEL_BURN_PER_LAP = 1.6  # estimated fuel burn per lap (kg/lap)

# ---------------------------------------------------------------------------
# Kalman filter
# ---------------------------------------------------------------------------
KF_CLIFF_THRESHOLD = 0.08  # s/lap step in KF deg rate that signals a cliff

# ---------------------------------------------------------------------------
# Model training splits
# ---------------------------------------------------------------------------
TRAIN_YEARS = [2021, 2022, 2023]
TEST_YEARS = [2024]
CONFORMAL_CAL_FRAC = 0.15  # fraction of training data held for conformal calibration

# ---------------------------------------------------------------------------
# Circuit-specific tyre degradation multipliers (relative to baseline 1.0)
# Higher = more aggressive degradation at that circuit.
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
