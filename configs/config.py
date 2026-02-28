# configs/config.py
# Central configuration for the Carbon Credit MRV System

# ── GEE ──────────────────────────────────────────────────────────────────────
GEE_PROJECT = "vocal-park-408708"

# ── SATELLITE COLLECTIONS ────────────────────────────────────────────────────
SENTINEL2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
SENTINEL1_COLLECTION = "COPERNICUS/S1_GRD"
GEDI_COLLECTION      = "LARSE/GEDI/GEDI04_A_002_MONTHLY"

# ── CLOUD MASKING ────────────────────────────────────────────────────────────
MAX_CLOUD_COVER = 20          # % — skip images cloudier than this

# ── FEATURE THRESHOLDS ───────────────────────────────────────────────────────
NDVI_DENSE_FOREST    = 0.6
NDVI_MODERATE_FOREST = 0.4
NDVI_SPARSE_FOREST   = 0.2

# ── FOREST COVER CLASSES ─────────────────────────────────────────────────────
FOREST_CLASSES = {
    0: "Non-Forest",
    1: "Sparse/Degraded",
    2: "Moderate Forest",
    3: "Dense Forest",
    4: "Water"
}

# ── DEFORESTATION ALERT THRESHOLDS ───────────────────────────────────────────
SAR_DROP_THRESHOLD  = -5.0    # dB — SAR backscatter drop to trigger alert
NDVI_DROP_THRESHOLD = -0.25   # NDVI drop to trigger alert
MIN_ALERT_AREA_HA   = 1.0     # Minimum connected area in hectares

# ── CARBON CALCULATION CONSTANTS (IPCC 2006) ─────────────────────────────────
BGB_RATIO       = 0.26        # Below Ground Biomass = AGB x 0.26
CARBON_FRACTION = 0.47        # Carbon = Total Biomass x 0.47
CO2_FACTOR      = 3.67        # CO2e = Carbon x 3.67
BUFFER_POOL     = 0.15        # 15% conservative buffer (Verra VCS)

# ── SAMPLING ─────────────────────────────────────────────────────────────────
# Product 1 — Forest Cover (ESA WorldCover: 1.2M total / 6 zones)
SAMPLES_PER_ZONE_FOREST        = 200000

# Product 2 — Deforestation (Hansen Global Forest Change: 200K total / 6 zones)
SAMPLES_PER_ZONE_DEFORESTATION = 33000

# Product 3 — Carbon Stock (GEDI Level 4A: 500K total / 6 zones)
SAMPLES_PER_ZONE_CARBON        = 83000

BLOCK_SIZE_KM    = 50         # Spatial block size for train/test split (~0.5 degrees)
TRAIN_RATIO      = 0.70
VAL_RATIO        = 0.20
TEST_RATIO       = 0.10

# ── GLOBAL TRAINING ZONES ────────────────────────────────────────────────────
TRAINING_ZONES = {
    "tropical_wet": {
        "name": "Amazon Basin",
        "bounds": [-75, -10, -45, 5],   # [west, south, east, north]
        "forest_type": "Dense tropical rainforest"
    },
    "tropical_dry": {
        "name": "South Asia (India)",
        "bounds": [72, 8, 88, 28],
        "forest_type": "Dry deciduous, monsoon forest"
    },
    "central_africa": {
        "name": "Congo Basin",
        "bounds": [15, -5, 30, 5],
        "forest_type": "Tropical evergreen"
    },
    "temperate": {
        "name": "Western Europe",
        "bounds": [-5, 45, 20, 58],
        "forest_type": "Broadleaf, 4 seasons"
    },
    "boreal": {
        "name": "Canada",
        "bounds": [-120, 50, -90, 65],
        "forest_type": "Coniferous, cold climate"
    },
    "southeast_asia": {
        "name": "Borneo/Sumatra",
        "bounds": [108, -5, 120, 7],
        "forest_type": "Highest biomass on Earth"
    }
}

# ── MODEL PARAMETERS ─────────────────────────────────────────────────────────
RANDOM_FOREST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 20,
    "min_samples_split": 10,
    "random_state": 42,
    "n_jobs": -1
}

XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42
}

# ── OUTPUT PATHS ─────────────────────────────────────────────────────────────
MODEL_DIR  = "models/"
OUTPUT_DIR = "outputs/"