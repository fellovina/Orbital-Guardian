"""Central configuration: paths, allowed columns, flags and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

TRAIN_CSV = RAW_DIR / "train_data.csv"
TEST_CSV = RAW_DIR / "test_data.csv"

# Only these input columns may be used (plus `risk`, which is the target).
ALLOWED_COLS = [
    "event_id", "time_to_tca", "miss_distance", "relative_speed",
    "relative_position_r", "relative_position_t", "relative_position_n",
    "c_object_type", "c_sigma_r", "t_sigma_r", "max_risk_estimate", "F10", "AP",
]
TARGET_COL = "risk"

# --- Flags ---------------------------------------------------------------
# Whether risk values of EARLIER CDMs may be used as input features.
USE_PAST_RISK = False
# Whether to also train on prediction points with time_to_tca < 2 days (experiment only).
INCLUDE_LT2_POINTS = False

# --- Constants -----------------------------------------------------------
RANDOM_STATE = 42
N_FOLDS = 5
MIN_TTC_DAYS = 2.0          # test data only contains CDMs with time_to_tca >= 2 days
RISK_FLOOR = -30.0          # log10(Pc) floor value meaning Pc ~ 0
RISK_CLIP = -10.0           # regression targets are clipped to this lower bound

# Risk tier thresholds (NASA CA Handbook / ESA, as given by the challenge)
CRITICAL_RISK = -4.0
ELEVATED_RISK = -6.0
CRITICAL_MD = 1000.0        # meters
ELEVATED_MD = 5000.0        # meters

TIERS = ["Safe", "Elevated", "Critical"]   # class index 0, 1, 2

# Covariance sigmas at/above this value are treated as sentinels (observed value ~6.378e7 m,
# i.e. 10x Earth radius - physically meaningless for a position uncertainty).
SIGMA_SENTINEL = 1e7

# Horizon buckets (days to TCA) for per-horizon reporting
HORIZON_BUCKETS = [(6, 7), (5, 6), (4, 5), (3, 4), (2, 3)]
