# src/product2_deforestation.py
# Product 2 — Deforestation Alert System Pipeline

import ee
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os
from loguru import logger
from src.gee_init import initialize_gee, get_boundary, get_sentinel2, get_sentinel1
from src.feature_engineering import get_s2_composite, get_s1_composite, get_combined_features
from src.data_sampling import sample_all_deforestation, export_to_drive, spatial_block_split
from configs.config import (
    XGBOOST_PARAMS, MODEL_DIR, OUTPUT_DIR,
    SAR_DROP_THRESHOLD, NDVI_DROP_THRESHOLD, MIN_ALERT_AREA_HA
)


# ── TRAINING DATA PREPARATION ─────────────────────────────────────────────────

def prepare_deforestation_data(df: pd.DataFrame):
    """
    Prepare features and labels for deforestation model training.

    Features used:
    - Before/after values for all 8 bands
    - Delta (change) values for all 8 bands
    Total: 24 features per pixel pair

    Args:
        df : DataFrame from GEE export
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    # Before features
    before_cols = [
        "before_NDVI", "before_EVI", "before_NDRE",
        "before_NBR",  "before_NDWI","before_VH",
        "before_VV",   "before_VH_VV"
    ]

    # After features
    after_cols = [
        "after_NDVI", "after_EVI", "after_NDRE",
        "after_NBR",  "after_NDWI","after_VH",
        "after_VV",   "after_VH_VV"
    ]

    # Delta (change) features — most important for detecting deforestation
    delta_cols = [
        "delta_NDVI", "delta_EVI", "delta_NDRE",
        "delta_NBR",  "delta_NDWI","delta_VH",
        "delta_VV",   "delta_VH_VV"
    ]

    feature_cols = before_cols + after_cols + delta_cols

    # Drop rows with missing values
    df = df.dropna(subset=feature_cols + ["label"])

    # Apply spatial block split
    df = spatial_block_split(df)

    train = df[df["split"] == "train"]
    val   = df[df["split"] == "val"]
    test  = df[df["split"] == "test"]

    X_train, y_train = train[feature_cols].values, train["label"].values.astype(int)
    X_val,   y_val   = val[feature_cols].values,   val["label"].values.astype(int)
    X_test,  y_test  = test[feature_cols].values,  test["label"].values.astype(int)

    # Log class balance
    logger.info(f"Train — Loss: {y_train.sum()} | No-loss: {(y_train==0).sum()}")
    logger.info(f"Val   — Loss: {y_val.sum()}   | No-loss: {(y_val==0).sum()}")
    logger.info(f"Test  — Loss: {y_test.sum()}  | No-loss: {(y_test==0).sum()}")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ── TRAINING ──────────────────────────────────────────────────────────────────

def train_deforestation_model(X_train: np.ndarray, y_train: np.ndarray,
                               X_val: np.ndarray,   y_val: np.ndarray) -> XGBClassifier:
    """
    Train XGBoost classifier for deforestation detection.

    XGBoost is chosen over Random Forest because:
    - Better performance on binary classification (loss vs no-loss)
    - Handles class imbalance better
    - Faster inference for real-time alerts

    Args:
        X_train, y_train : Training data
        X_val,   y_val   : Validation data for early stopping
    Returns:
        Trained XGBClassifier
    """
    logger.info("Training XGBoost deforestation classifier...")

    # Calculate class weight to handle imbalance
    # Deforestation pixels are rare — weight them higher
    n_negative = (y_train == 0).sum()
    n_positive = (y_train == 1).sum()
    scale_pos_weight = n_negative / n_positive
    logger.info(f"Class weight (scale_pos_weight): {scale_pos_weight:.2f}")

    model = XGBClassifier(
        **XGBOOST_PARAMS,
        scale_pos_weight=scale_pos_weight,  # Handle class imbalance
        use_label_encoder=False,
        eval_metric="logloss",
        early_stopping_rounds=20            # Stop if val loss doesn't improve
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=50                          # Print every 50 rounds
    )

    logger.success("XGBoost training complete")
    return model


def evaluate_deforestation_model(model: XGBClassifier,
                                  X_test: np.ndarray, y_test: np.ndarray):
    """
    Evaluate deforestation model on test set.
    Focus on precision and recall — false alarms are costly.

    High precision = few false alarms (important for trust)
    High recall    = catches most real deforestation events (important for monitoring)
    """
    preds      = model.predict(X_test)
    probs      = model.predict_proba(X_test)[:, 1]
    test_acc   = accuracy_score(y_test, preds)

    logger.info(f"Test Accuracy: {test_acc:.4f}")
    logger.info("\nClassification Report:\n" +
                classification_report(y_test, preds,
                                      target_names=["No Loss", "Forest Loss"]))

    # Feature importance
    feature_cols = [
        "before_NDVI", "before_EVI", "before_NDRE", "before_NBR",
        "before_NDWI", "before_VH",  "before_VV",   "before_VH_VV",
        "after_NDVI",  "after_EVI",  "after_NDRE",  "after_NBR",
        "after_NDWI",  "after_VH",   "after_VV",    "after_VH_VV",
        "delta_NDVI",  "delta_EVI",  "delta_NDRE",  "delta_NBR",
        "delta_NDWI",  "delta_VH",   "delta_VV",    "delta_VH_VV"
    ]

    importances = dict(zip(feature_cols, model.feature_importances_))
    logger.info("Top 5 Most Important Features:")
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1])[:5]:
        logger.info(f"  {feat}: {imp:.4f}")

    return test_acc


def save_model(model: XGBClassifier):
    """Save trained deforestation model."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, "deforestation_model.pkl")
    joblib.dump(model, path)
    logger.success(f"Model saved: {path}")


def load_model() -> XGBClassifier:
    """Load trained deforestation model."""
    path = os.path.join(MODEL_DIR, "deforestation_model.pkl")
    model = joblib.load(path)
    logger.info(f"Model loaded: {path}")
    return model


# ── ALERT SYSTEM ──────────────────────────────────────────────────────────────

def check_deforestation_alert(bounds: list,
                               before_start: str, before_end: str,
                               after_start: str,  after_end: str) -> dict:
    """
    Check for deforestation alerts in a given area by comparing
    two time periods using the dual SAR + Optical approach.

    Both sensors must agree to fire an alert:
    - SAR drop  > 5dB   (structural change — trees removed)
    - NDVI drop > 0.25  (vegetation loss — canopy gone)

    This dual requirement reduces false alarms to near zero.

    Args:
        bounds       : [west, south, east, north]
        before_start : Start of before period "YYYY-MM-DD"
        before_end   : End of before period "YYYY-MM-DD"
        after_start  : Start of after period "YYYY-MM-DD"
        after_end    : End of after period "YYYY-MM-DD"
    Returns:
        Dict with alert details
    """
    logger.info(f"Checking deforestation alerts for bounds: {bounds}")
    logger.info(f"Before: {before_start} to {before_end}")
    logger.info(f"After:  {after_start} to {after_end}")

    region = get_boundary(bounds)

    # Before composites
    s2_before = get_sentinel2(bounds, before_start, before_end)
    s1_before = get_sentinel1(bounds, before_start, before_end)
    before_s2 = get_s2_composite(s2_before, bounds)
    before_s1 = get_s1_composite(s1_before, bounds)

    # After composites
    s2_after = get_sentinel2(bounds, after_start, after_end)
    s1_after = get_sentinel1(bounds, after_start, after_end)
    after_s2 = get_s2_composite(s2_after, bounds)
    after_s1 = get_s1_composite(s1_after, bounds)

    # Compute changes
    ndvi_before = before_s2.select("NDVI")
    ndvi_after  = after_s2.select("NDVI")
    delta_ndvi  = ndvi_after.subtract(ndvi_before)

    vh_before   = before_s1.select("VH")
    vh_after    = after_s1.select("VH")
    delta_vh    = vh_after.subtract(vh_before)

    # Dual sensor alert condition
    # Both SAR AND optical must show significant drop
    sar_alert  = delta_vh.lt(SAR_DROP_THRESHOLD)       # SAR drop > 5dB
    ndvi_alert = delta_ndvi.lt(NDVI_DROP_THRESHOLD)    # NDVI drop > 0.25
    alert_mask = sar_alert.And(ndvi_alert)             # BOTH must agree

    # Calculate alerted area
    pixel_area    = ee.Image.pixelArea().divide(10000)  # hectares
    alerted_area  = pixel_area.updateMask(alert_mask).reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=region,
        scale=100,
        maxPixels=1e10
    ).get("area").getInfo()

    # Only fire alert if area > minimum threshold (filters single pixel noise)
    alert_fired = alerted_area > MIN_ALERT_AREA_HA

    alert = {
        "alert_fired":     alert_fired,
        "alerted_area_ha": round(alerted_area, 2),
        "bounds":          bounds,
        "before_period":   f"{before_start} to {before_end}",
        "after_period":    f"{after_start} to {after_end}",
        "sar_threshold":   SAR_DROP_THRESHOLD,
        "ndvi_threshold":  NDVI_DROP_THRESHOLD,
    }

    if alert_fired:
        logger.warning(f"DEFORESTATION ALERT FIRED — {alerted_area:.2f} ha affected!")
    else:
        logger.success(f"No significant deforestation detected — {alerted_area:.2f} ha flagged (below threshold)")

    return alert


# ── FULL PIPELINE ─────────────────────────────────────────────────────────────

def run_product2_pipeline(training_csv: str = None, bounds: list = None,
                          before_start: str = "2022-01-01", before_end: str = "2022-12-31",
                          after_start:  str = "2023-01-01", after_end:  str = "2023-12-31"):
    """
    Full Product 2 pipeline:
    1. Sample training data (or load from CSV)
    2. Train XGBoost classifier
    3. Evaluate model
    4. Save model
    5. Run deforestation alert check for target area

    Args:
        training_csv : Path to exported CSV from GEE (optional)
        bounds       : [west, south, east, north] for alert check
        before/after : Time periods to compare for alert
    """
    logger.info("=" * 60)
    logger.info("PRODUCT 2 — DEFORESTATION ALERT SYSTEM")
    logger.info("=" * 60)

    if training_csv and os.path.exists(training_csv):
        logger.info(f"Loading training data from {training_csv}")
        df = pd.read_csv(training_csv)
    else:
        logger.info("No CSV found — starting GEE sampling...")
        samples = sample_all_deforestation()
        export_to_drive(samples, "product2_deforestation_samples")
        logger.info("Export started. Download CSV from Google Drive and re-run with training_csv path.")
        return

    # Train
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_deforestation_data(df)
    model = train_deforestation_model(X_train, y_train, X_val, y_val)

    # Evaluate
    evaluate_deforestation_model(model, X_test, y_test)

    # Save
    save_model(model)

    # Run alert check if bounds provided
    if bounds:
        alert = check_deforestation_alert(
            bounds, before_start, before_end, after_start, after_end
        )
        return alert


if __name__ == "__main__":
    initialize_gee()

    # Quick test — check deforestation alert for small area near Bangalore
    logger.info("Testing Product 2 — deforestation alert for Bangalore region...")
    bounds = [77, 12, 78, 13]

    alert = check_deforestation_alert(
        bounds,
        before_start="2022-01-01", before_end="2022-12-31",
        after_start ="2023-01-01", after_end ="2023-12-31"
    )

    logger.info(f"Alert fired: {alert['alert_fired']}")
    logger.info(f"Affected area: {alert['alerted_area_ha']} ha")
    logger.success("product2_deforestation.py test passed!")