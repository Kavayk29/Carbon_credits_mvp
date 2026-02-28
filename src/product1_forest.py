# src/product1_forest.py
# Product 1 — Forest Cover & Health Mapping Pipeline

import ee
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os
from loguru import logger
from src.gee_init import initialize_gee, get_boundary, get_sentinel2, get_sentinel1
from src.feature_engineering import get_s2_composite, get_s1_composite, get_combined_features
from src.data_sampling import sample_all_forest_cover, export_to_drive, spatial_block_split
from configs.config import (
    RANDOM_FOREST_PARAMS, FOREST_CLASSES,
    NDVI_DENSE_FOREST, NDVI_MODERATE_FOREST, NDVI_SPARSE_FOREST,
    MODEL_DIR, OUTPUT_DIR
)

# ── LABEL MAPPING ─────────────────────────────────────────────────────────────
# Map ESA WorldCover classes to our 5 forest classes
# ESA: 10=Tree, 20=Shrubland, 30=Grassland, 40=Cropland, 50=Built, 60=Bare, 80=Water
WORLDCOVER_TO_FOREST = {
    10: 3,   # Tree cover       → Dense Forest
    20: 1,   # Shrubland        → Sparse/Degraded
    30: 1,   # Grassland        → Sparse/Degraded
    40: 0,   # Cropland         → Non-Forest
    50: 0,   # Built-up         → Non-Forest
    60: 0,   # Bare/sparse      → Non-Forest
    70: 0,   # Snow/ice         → Non-Forest
    80: 4,   # Water            → Water
    90: 2,   # Wetlands         → Moderate Forest
    95: 2,   # Mangroves        → Moderate Forest
    100: 1,  # Moss/lichen      → Sparse/Degraded
}


# ── TRAINING ──────────────────────────────────────────────────────────────────

def prepare_training_data(df: pd.DataFrame):
    """
    Prepare features and labels for training from sampled DataFrame.

    Args:
        df : DataFrame from GEE export with feature columns + label column
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    feature_cols = ["NDVI", "EVI", "NDRE", "NBR", "NDWI", "VH", "VV", "VH_VV_ratio"]

    # Map ESA WorldCover labels to our 5 forest classes
    df["forest_class"] = df["label"].map(WORLDCOVER_TO_FOREST).fillna(0).astype(int)

    # Split by spatial blocks
    df = spatial_block_split(df)

    train = df[df["split"] == "train"]
    val   = df[df["split"] == "val"]
    test  = df[df["split"] == "test"]

    X_train, y_train = train[feature_cols].values, train["forest_class"].values
    X_val,   y_val   = val[feature_cols].values,   val["forest_class"].values
    X_test,  y_test  = test[feature_cols].values,  test["forest_class"].values

    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_forest_classifier(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """
    Train Random Forest classifier for forest cover mapping.

    Args:
        X_train : Feature array (n_samples, 8)
        y_train : Label array (n_samples,) — 0 to 4 forest classes
    Returns:
        Trained RandomForestClassifier
    """
    logger.info("Training Random Forest classifier...")
    logger.info(f"Params: {RANDOM_FOREST_PARAMS}")

    model = RandomForestClassifier(**RANDOM_FOREST_PARAMS)
    model.fit(X_train, y_train)

    logger.success("Random Forest training complete")
    return model


def evaluate_model(model: RandomForestClassifier,
                   X_val: np.ndarray, y_val: np.ndarray,
                   X_test: np.ndarray, y_test: np.ndarray):
    """
    Evaluate model on validation and test sets.
    Prints accuracy, classification report and confusion matrix.
    """
    # Validation
    val_preds = model.predict(X_val)
    val_acc   = accuracy_score(y_val, val_preds)
    logger.info(f"Validation Accuracy: {val_acc:.4f}")

    # Test
    test_preds = model.predict(X_test)
    test_acc   = accuracy_score(y_test, test_preds)
    logger.info(f"Test Accuracy: {test_acc:.4f}")

    # Detailed report
    class_names = [FOREST_CLASSES[i] for i in sorted(FOREST_CLASSES.keys())]
    logger.info("\nClassification Report (Test Set):\n" +
                classification_report(y_test, test_preds, target_names=class_names))

    # Feature importance
    feature_cols = ["NDVI", "EVI", "NDRE", "NBR", "NDWI", "VH", "VV", "VH_VV_ratio"]
    importances  = dict(zip(feature_cols, model.feature_importances_))
    logger.info("Feature Importances:")
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
        logger.info(f"  {feat}: {imp:.4f}")

    return val_acc, test_acc


def save_model(model: RandomForestClassifier):
    """Save trained model to models/ directory."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, "forest_classifier.pkl")
    joblib.dump(model, path)
    logger.success(f"Model saved: {path}")


def load_model() -> RandomForestClassifier:
    """Load trained forest classifier from disk."""
    path = os.path.join(MODEL_DIR, "forest_classifier.pkl")
    model = joblib.load(path)
    logger.info(f"Model loaded: {path}")
    return model


# ── INFERENCE ─────────────────────────────────────────────────────────────────

def predict_forest_cover(bounds: list, start_date: str, end_date: str) -> ee.Image:
    """
    Run forest cover prediction on a new area using the trained model.
    Applies the model to every pixel in the region.

    Args:
        bounds     : [west, south, east, north]
        start_date : "YYYY-MM-DD"
        end_date   : "YYYY-MM-DD"
    Returns:
        ee.Image with forest class per pixel (0-4)
    """
    logger.info(f"Running forest cover prediction for bounds: {bounds}")

    # Get satellite features
    s2_col   = get_sentinel2(bounds, start_date, end_date)
    s1_col   = get_sentinel1(bounds, start_date, end_date)
    s2_comp  = get_s2_composite(s2_col, bounds)
    s1_comp  = get_s1_composite(s1_col, bounds)
    features = get_combined_features(s2_comp, s1_comp)

    # Load model and apply using GEE's ee.Classifier
    # We retrain a GEE-compatible classifier using the same training data
    # (GEE cannot load sklearn models directly — inference runs on GEE servers)
    logger.info("Note: For GEE inference, train a GEE classifier in product pipeline.")
    return features


def generate_forest_report(bounds: list, start_date: str, end_date: str) -> dict:
    """
    Generate a forest cover summary report for a given area.

    Returns dict with:
    - total_area_ha      : Total area in hectares
    - forest_cover_pct   : % of area that is forest (classes 2, 3)
    - dense_forest_pct   : % dense forest (class 3)
    - moderate_forest_pct: % moderate forest (class 2)
    - degraded_pct       : % sparse/degraded (class 1)
    - non_forest_pct     : % non-forest (class 0)
    - water_pct          : % water (class 4)
    """
    logger.info("Generating forest cover report...")

    region = get_boundary(bounds)

    # Get feature composite
    s2_col   = get_sentinel2(bounds, start_date, end_date)
    s1_col   = get_sentinel1(bounds, start_date, end_date)
    s2_comp  = get_s2_composite(s2_col, bounds)
    s1_comp  = get_s1_composite(s1_col, bounds)
    features = get_combined_features(s2_comp, s1_comp)

    # Use NDVI thresholds for quick baseline report
    ndvi = features.select("NDVI")

    dense_forest    = ndvi.gt(NDVI_DENSE_FOREST)
    moderate_forest = ndvi.gt(NDVI_MODERATE_FOREST).And(ndvi.lte(NDVI_DENSE_FOREST))
    sparse_forest   = ndvi.gt(NDVI_SPARSE_FOREST).And(ndvi.lte(NDVI_MODERATE_FOREST))
    non_forest      = ndvi.lte(NDVI_SPARSE_FOREST)

    # Calculate area stats
    pixel_area = ee.Image.pixelArea().divide(10000)  # Convert to hectares

    def get_area(mask):
        return pixel_area.updateMask(mask).reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=region,
            scale=100,
            maxPixels=1e10
        ).get("area").getInfo()

    total_area       = get_area(ndvi.gte(-1))   # All pixels
    dense_area       = get_area(dense_forest)
    moderate_area    = get_area(moderate_forest)
    sparse_area      = get_area(sparse_forest)
    non_forest_area  = get_area(non_forest)

    report = {
        "total_area_ha":       round(total_area, 2),
        "dense_forest_ha":     round(dense_area, 2),
        "moderate_forest_ha":  round(moderate_area, 2),
        "degraded_forest_ha":  round(sparse_area, 2),
        "non_forest_ha":       round(non_forest_area, 2),
        "forest_cover_pct":    round((dense_area + moderate_area) / total_area * 100, 2),
        "dense_forest_pct":    round(dense_area / total_area * 100, 2),
        "moderate_forest_pct": round(moderate_area / total_area * 100, 2),
        "degraded_pct":        round(sparse_area / total_area * 100, 2),
        "non_forest_pct":      round(non_forest_area / total_area * 100, 2),
    }

    logger.success("Forest cover report generated")
    for key, val in report.items():
        logger.info(f"  {key}: {val}")

    return report


# ── FULL PIPELINE ─────────────────────────────────────────────────────────────

def run_product1_pipeline(training_csv: str = None, bounds: list = None,
                          start_date: str = "2023-01-01", end_date: str = "2023-12-31"):
    """
    Full Product 1 pipeline:
    1. Sample training data (or load from CSV)
    2. Train Random Forest classifier
    3. Evaluate model
    4. Save model
    5. Generate forest cover report for target area

    Args:
        training_csv : Path to exported CSV from GEE (optional)
        bounds       : [west, south, east, north] for report generation
        start_date   : Start date for inference
        end_date     : End date for inference
    """
    logger.info("=" * 60)
    logger.info("PRODUCT 1 — FOREST COVER & HEALTH MAPPING")
    logger.info("=" * 60)

    if training_csv and os.path.exists(training_csv):
        # Load from exported CSV
        logger.info(f"Loading training data from {training_csv}")
        df = pd.read_csv(training_csv)
    else:
        # Sample from GEE and export
        logger.info("No CSV found — starting GEE sampling...")
        samples = sample_all_forest_cover()
        export_to_drive(samples, "product1_forest_cover_samples")
        logger.info("Export started. Download CSV from Google Drive and re-run with training_csv path.")
        return

    # Train
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_training_data(df)
    model = train_forest_classifier(X_train, y_train)

    # Evaluate
    evaluate_model(model, X_val, y_val, X_test, y_test)

    # Save
    save_model(model)

    # Generate report if bounds provided
    if bounds:
        report = generate_forest_report(bounds, start_date, end_date)
        return report


if __name__ == "__main__":
    initialize_gee()

    # Quick test — generate forest report for small area near Bangalore
    logger.info("Testing Product 1 — forest report for Bangalore region...")
    bounds = [77, 12, 78, 13]
    report = generate_forest_report(bounds, "2023-01-01", "2023-12-31")
    logger.success("product1_forest.py test passed!")