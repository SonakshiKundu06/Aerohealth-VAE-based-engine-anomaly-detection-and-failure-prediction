"""Central configuration for AeroHealth."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

# ----- file paths -----
TRAIN_RAW = RAW_DIR / "train_FD001.txt"
TEST_RAW = RAW_DIR / "test_FD001.txt"
RUL_RAW = RAW_DIR / "RUL_FD001.txt"
TRAIN_PROCESSED = PROCESSED_DIR / "train_processed.csv"
TEST_PROCESSED = PROCESSED_DIR / "test_processed.csv"

SCALER_PATH = MODELS_DIR / "scaler.joblib"
SELECTED_SENSORS_PATH = MODELS_DIR / "selected_sensors.json"
VAE_PATH = MODELS_DIR / "vae_model.keras"
THRESHOLD_PATH = MODELS_DIR / "anomaly_threshold.json"
XGB_PATH = MODELS_DIR / "xgboost_rul_model.json"   # native XGBoost format: loads across XGBoost versions
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# ----- raw columns -----
INDEX_COLS = ["unit", "cycle"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
ALL_SENSORS = [f"s{i}" for i in range(1, 22)]
RAW_COLUMNS = INDEX_COLS + SETTING_COLS + ALL_SENSORS

# C-MAPSS sensor descriptions (for display)
SENSOR_DESCRIPTIONS = {
    "s1": "T2 - Total temperature at fan inlet",
    "s2": "T24 - Total temperature at LPC outlet",
    "s3": "T30 - Total temperature at HPC outlet",
    "s4": "T50 - Total temperature at LPT outlet",
    "s5": "P2 - Pressure at fan inlet",
    "s6": "P15 - Total pressure in bypass duct",
    "s7": "P30 - Total pressure at HPC outlet",
    "s8": "Nf - Physical fan speed",
    "s9": "Nc - Physical core speed",
    "s10": "epr - Engine pressure ratio",
    "s11": "Ps30 - Static pressure at HPC outlet",
    "s12": "phi - Ratio of fuel flow to Ps30",
    "s13": "NRf - Corrected fan speed",
    "s14": "NRc - Corrected core speed",
    "s15": "BPR - Bypass ratio",
    "s16": "farB - Burner fuel-air ratio",
    "s17": "htBleed - Bleed enthalpy",
    "s18": "Nf_dmd - Demanded fan speed",
    "s19": "PCNfR_dmd - Demanded corrected fan speed",
    "s20": "W31 - HPT coolant bleed",
    "s21": "W32 - LPT coolant bleed",
}

# ----- preprocessing -----
N_SENSORS_TO_KEEP = 12       # brief: ~8-12 useful sensors
MIN_UNIQUE_VALUES = 3        # sensors with <= this many distinct values are "no variation"
VAL_FRACTION = 0.2           # fraction of training engines held out for validation
RANDOM_SEED = 42
RUL_CAP = 125                # piece-wise linear RUL target (standard for C-MAPSS)

# ----- VAE -----
HEALTHY_RUL_MIN = 100        # VAE trained on cycles with RUL > 100
LATENT_DIM = 4
VAE_HIDDEN = (32, 16)
VAE_BETA = 1.0               # KL weight (standard ELBO)
VAE_ACTIVATION = "tanh"       # bounded activations: stops the VAE extrapolating to degraded readings
VAE_EPOCHS = 200
VAE_BATCH = 128
VAE_LR = 1e-3
THRESHOLD_PERCENTILE = 99.0  # percentile of healthy-validation scores
ANOMALY_LABEL_RUL = 100      # ground truth "degraded" label used to evaluate the detector
TOP_K_SENSORS = 3

# ----- RUL model -----
ROLL_WINDOW = 5
SLOPE_WINDOW = 10
XGB_PARAMS = dict(
    n_estimators=1500,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=1.0,
    early_stopping_rounds=50,
    random_state=RANDOM_SEED,
    n_jobs=2,
)

# ----- failure-risk bands (predicted RUL, cycles) -----
HIGH_RISK_MAX = 30     # <= 30  -> High
MEDIUM_RISK_MAX = 60   # 31-60  -> Medium ; > 60 -> Low
