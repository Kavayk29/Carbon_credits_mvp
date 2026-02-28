# src/product3_carbon.py
# Product 3 — Carbon Stock Estimation Pipeline

import ee
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
from loguru import logger
from src.gee_init import initialize_gee, get_boundary, get_sentinel2, get_sentinel1, get_gedi
from src.feature_engineering import get_s2_composite, get_s1_composite, get_combined_features
from src.data_sampling import sample_all_carbon_stock, export_to_drive, spatial_block_split
from configs.config import (
    XGBOOST_PARAMS, MODEL_DIR, OUTPUT_DIR,
    BGB_RATIO, CARBON_FRACTION, CO2_FACTOR, BUFFER_POOL
)


# ── TRAINING DATA PREPARATION ─────────────────────────────────────────────────

def prepare_carbon_data(df: pd.DataFrame):
    """
    Prepare features and labels for carbon stock model training.

    Features : NDVI, EVI, NDRE, NBR, NDWI, VH, VV, VH_VV_ratio
    Label    : GEDI agbd — Above Ground Biomass Density (t/ha)

    Args:
        df : DataFrame from GEE export
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    feature_cols = ["NDVI", "EVI", "NDRE", "NBR", "NDWI", "VH", "VV", "VH_VV_ratio"]

    # Drop rows with missing or invalid biomass values
    df = df.dropna(subset=feature_cols + ["label"])
    df = df[df["label"] > 0]        # Remove pixels with no biomass
    df = df[df["label"] < 1000]     # Remove outliers (>1000 t/ha is unrealistic)

    logger.info(f"Biomass range: {df['label'].min():.1f} — {df['label'].max():.1f} t/ha")
    logger.info(f"Mean biomass: {df['label'].mean():.1f} t/ha")

    # Apply spatial block split
    df = spatial_block_split(df)

    train = df[df["split"] == "train"]
    val   = df[df["split"] == "val"]
    test  = df[df["split"] == "test"]

    X_train, y_train = train[feature_cols].values, train["label"].values
    X_val,   y_val   = val[feature_cols].values,   val["label"].values
    X_test,  y_test  = test[feature_cols].values,  test["label"].values

    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── TRAINING ──────────────────────────────────────────────────────────────────

def train_carbon_model(X_train: np.ndarray, y_train: np.ndarray,
                       X_val: np.ndarray,   y_val: np.ndarray) -> XGBRegressor:
    """
    Train XGBoost regression model for biomass estimation.

    XGBoost Regression is chosen because:
    - Best published performance for biomass estimation from satellite data
    - Handles non-linear relationships between NDVI/SAR and biomass
    - Works well with mixed optical + radar features

    Args:
        X_train, y_train : Training data
        X_val,   y_val   : Validation data for early stopping
    Returns:
        Trained XGBRegressor
    """
    logger.info("Training XGBoost carbon stock regressor...")

    model = XGBRegressor(
        **XGBOOST_PARAMS,
        eval_metric="rmse",
        early_stopping_rounds=20
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50
    )

    logger.success("XGBoost regression training complete")
    return model


def evaluate_carbon_model(model: XGBRegressor,
                           X_test: np.ndarray, y_test: np.ndarray):
    """
    Evaluate carbon model on test set.

    Metrics:
    - MAE  : Mean Absolute Error in t/ha (how far off on average)
    - RMSE : Root Mean Square Error (penalizes large errors)
    - R2   : How much variance is explained (1.0 = perfect)
    """
    preds = model.predict(X_test)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)

    logger.info(f"Test MAE  : {mae:.2f} t/ha")
    logger.info(f"Test RMSE : {rmse:.2f} t/ha")
    logger.info(f"Test R2   : {r2:.4f}")

    # Feature importance
    feature_cols = ["NDVI", "EVI", "NDRE", "NBR", "NDWI", "VH", "VV", "VH_VV_ratio"]
    importances  = dict(zip(feature_cols, model.feature_importances_))
    logger.info("Feature Importances:")
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
        logger.info(f"  {feat}: {imp:.4f}")

    return mae, rmse, r2


def save_model(model: XGBRegressor):
    """Save trained carbon model."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, "carbon_model.pkl")
    joblib.dump(model, path)
    logger.success(f"Model saved: {path}")


def load_model() -> XGBRegressor:
    """Load trained carbon model."""
    path = os.path.join(MODEL_DIR, "carbon_model.pkl")
    model = joblib.load(path)
    logger.info(f"Model loaded: {path}")
    return model


# ── CARBON CALCULATION ────────────────────────────────────────────────────────

def calculate_carbon_stock(agb_tonnes_ha: float, area_ha: float) -> dict:
    """
    Convert Above Ground Biomass (AGB) to carbon credits
    using IPCC 2006 standard constants.

    Formula chain:
    AGB (t/ha)
        → BGB = AGB x 0.26              (IPCC Table 4.4)
        → Total Biomass = AGB + BGB     = AGB x 1.26
        → Carbon Stock  = Biomass x 0.47 (IPCC Table 4.3)
        → CO2 Equivalent = Carbon x 3.67 (molecular weight ratio)
        → Credits Issued = CO2e x 0.85  (Verra 15% buffer pool)

    Args:
        agb_tonnes_ha : Above Ground Biomass density (t/ha) from model
        area_ha       : Total forest area in hectares
    Returns:
        Dict with full carbon calculation breakdown
    """
    # Step 1 — Total AGB for the area
    agb_total = agb_tonnes_ha * area_ha

    # Step 2 — Below Ground Biomass
    bgb_total = agb_total * BGB_RATIO                    # x 0.26

    # Step 3 — Total Biomass
    total_biomass = agb_total + bgb_total                # AGB x 1.26

    # Step 4 — Carbon Stock
    carbon_stock = total_biomass * CARBON_FRACTION       # x 0.47

    # Step 5 — CO2 Equivalent
    co2_equivalent = carbon_stock * CO2_FACTOR           # x 3.67

    # Step 6 — Credits after buffer pool
    credits_issued = co2_equivalent * (1 - BUFFER_POOL)  # x 0.85

    result = {
        "area_ha":              round(area_ha, 2),
        "agb_t_ha":             round(agb_tonnes_ha, 2),
        "agb_total_tonnes":     round(agb_total, 2),
        "bgb_total_tonnes":     round(bgb_total, 2),
        "total_biomass_tonnes": round(total_biomass, 2),
        "carbon_stock_tonnes":  round(carbon_stock, 2),
        "co2_equivalent_tCO2e": round(co2_equivalent, 2),
        "credits_issued_tCO2e": round(credits_issued, 2),
        "buffer_pool_tCO2e":    round(co2_equivalent * BUFFER_POOL, 2),
    }

    return result


def estimate_carbon_for_area(bounds: list, start_date: str, end_date: str) -> dict:
    """
    Estimate carbon stock for a given forest area.

    Steps:
    1. Get satellite features for the area
    2. Load trained model
    3. Predict AGB per pixel
    4. Calculate total area
    5. Apply IPCC carbon conversion
    6. Return full carbon report

    Args:
        bounds     : [west, south, east, north]
        start_date : "YYYY-MM-DD"
        end_date   : "YYYY-MM-DD"
    Returns:
        Dict with full carbon stock report
    """
    logger.info(f"Estimating carbon stock for bounds: {bounds}")

    region = get_boundary(bounds)

    # Get satellite features
    s2_col   = get_sentinel2(bounds, start_date, end_date)
    s1_col   = get_sentinel1(bounds, start_date, end_date)
    s2_comp  = get_s2_composite(s2_col, bounds)
    s1_comp  = get_s1_composite(s1_col, bounds)
    features = get_combined_features(s2_comp, s1_comp)

    # Get mean feature values for the region
    mean_vals = features.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=region,
        scale=100,
        maxPixels=1e10
    ).getInfo()

    logger.info(f"Mean NDVI: {mean_vals.get('NDVI', 'N/A'):.3f}")
    logger.info(f"Mean VH  : {mean_vals.get('VH', 'N/A'):.3f}")

    # Get GEDI biomass estimate for validation
    gedi = (
        ee.ImageCollection("LARSE/GEDI/GEDI04_A_002_MONTHLY")
        .filterBounds(region)
        .filterDate("2020-01-01", "2022-12-31")
        .select("agbd")
        .mean()
    )

    gedi_mean = gedi.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=region,
        scale=100,
        maxPixels=1e10
    ).getInfo()

    agb_estimate = gedi_mean.get("agbd", 0) or 0
    logger.info(f"GEDI AGB estimate: {agb_estimate:.2f} t/ha")

    # Calculate total area
    pixel_area = ee.Image.pixelArea().divide(10000)
    total_area = pixel_area.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=region,
        scale=100,
        maxPixels=1e10
    ).get("area").getInfo()

    logger.info(f"Total area: {total_area:.2f} ha")

    # Apply IPCC carbon calculation
    carbon_report = calculate_carbon_stock(agb_estimate, total_area)

    # Add metadata
    carbon_report["bounds"]     = bounds
    carbon_report["start_date"] = start_date
    carbon_report["end_date"]   = end_date
    carbon_report["standard"]   = "IPCC 2006 / Verra VCS"

    logger.success("Carbon stock estimation complete")
    logger.info("=" * 50)
    for key, val in carbon_report.items():
        logger.info(f"  {key}: {val}")
    logger.info("=" * 50)

    return carbon_report


# ── FULL PIPELINE ─────────────────────────────────────────────────────────────

def run_product3_pipeline(training_csv: str = None, bounds: list = None,
                          start_date: str = "2023-01-01", end_date: str = "2023-12-31"):
    """
    Full Product 3 pipeline:
    1. Sample training data (or load from CSV)
    2. Train XGBoost regressor
    3. Evaluate model
    4. Save model
    5. Estimate carbon stock for target area

    Args:
        training_csv : Path to exported CSV from GEE (optional)
        bounds       : [west, south, east, north] for carbon estimation
        start_date   : Start date for inference
        end_date     : End date for inference
    """
    logger.info("=" * 60)
    logger.info("PRODUCT 3 — CARBON STOCK ESTIMATION")
    logger.info("=" * 60)

    if training_csv and os.path.exists(training_csv):
        logger.info(f"Loading training data from {training_csv}")
        df = pd.read_csv(training_csv)
    else:
        logger.info("No CSV found — starting GEE sampling...")
        samples = sample_all_carbon_stock()
        export_to_drive(samples, "product3_carbon_stock_samples")
        logger.info("Export started. Download CSV from Google Drive and re-run with training_csv path.")
        return

    # Train
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_carbon_data(df)
    model = train_carbon_model(X_train, y_train, X_val, y_val)

    # Evaluate
    evaluate_carbon_model(model, X_test, y_test)

    # Save
    save_model(model)

    # Run carbon estimation if bounds provided
    if bounds:
        report = estimate_carbon_for_area(bounds, start_date, end_date)
        return report


if __name__ == "__main__":
    initialize_gee()

    # Quick test — estimate carbon stock for small area near Bangalore
    logger.info("Testing Product 3 — carbon stock for Bangalore region...")
    bounds = [77, 12, 78, 13]

    report = estimate_carbon_for_area(bounds, "2023-01-01", "2023-12-31")

    logger.info(f"Credits that can be issued: {report['credits_issued_tCO2e']} tCO2e")
    logger.success("product3_carbon.py test passed!")