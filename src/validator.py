# src/validator.py
# Accuracy assessment and validation for all 3 products

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score
)
import joblib
import os
from loguru import logger
from configs.config import FOREST_CLASSES, MODEL_DIR


# ── PRODUCT 1 VALIDATION ──────────────────────────────────────────────────────

def validate_forest_classifier(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Validate Product 1 — Forest Cover classifier.

    Metrics:
    - Overall accuracy
    - Per class precision, recall, F1
    - Confusion matrix

    Args:
        model  : Trained RandomForestClassifier
        X_test : Test features
        y_test : Test labels
    Returns:
        Dict with validation metrics
    """
    logger.info("=" * 60)
    logger.info("VALIDATING PRODUCT 1 — FOREST COVER CLASSIFIER")
    logger.info("=" * 60)

    preds    = model.predict(X_test)
    accuracy = accuracy_score(y_test, preds)

    class_names = [FOREST_CLASSES[i] for i in sorted(FOREST_CLASSES.keys())]

    logger.info(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    logger.info("\nClassification Report:\n" +
                classification_report(y_test, preds, target_names=class_names))

    # Confusion matrix
    cm = confusion_matrix(y_test, preds)
    logger.info("Confusion Matrix:")
    logger.info(f"\n{pd.DataFrame(cm, index=class_names, columns=class_names)}")

    # Per class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    logger.info("Per Class Accuracy:")
    for cls, acc in zip(class_names, per_class_acc):
        logger.info(f"  {cls}: {acc:.4f}")

    metrics = {
        "overall_accuracy": round(accuracy, 4),
        "per_class_accuracy": dict(zip(class_names, per_class_acc.round(4).tolist())),
        "confusion_matrix": cm.tolist()
    }

    return metrics


# ── PRODUCT 2 VALIDATION ──────────────────────────────────────────────────────

def validate_deforestation_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Validate Product 2 — Deforestation detector.

    Key metrics for deforestation detection:
    - Precision : Of all alerts fired, how many were real? (trust)
    - Recall    : Of all real events, how many did we catch? (coverage)
    - F1        : Balance between precision and recall

    High recall is critical — missing real deforestation is worse
    than a false alarm.

    Args:
        model  : Trained XGBClassifier
        X_test : Test features
        y_test : Test labels (0=no loss, 1=loss)
    Returns:
        Dict with validation metrics
    """
    logger.info("=" * 60)
    logger.info("VALIDATING PRODUCT 2 — DEFORESTATION DETECTOR")
    logger.info("=" * 60)

    preds    = model.predict(X_test)
    probs    = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, preds)

    logger.info(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    logger.info("\nClassification Report:\n" +
                classification_report(y_test, preds,
                                      target_names=["No Loss", "Forest Loss"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    logger.info(f"True Positives  (caught deforestation) : {tp}")
    logger.info(f"False Positives (false alarms)         : {fp}")
    logger.info(f"False Negatives (missed deforestation) : {fn}")
    logger.info(f"True Negatives  (correct no-alert)     : {tn}")
    logger.info(f"Precision : {precision:.4f}")
    logger.info(f"Recall    : {recall:.4f}")
    logger.info(f"F1 Score  : {f1:.4f}")

    metrics = {
        "overall_accuracy": round(accuracy, 4),
        "precision":        round(precision, 4),
        "recall":           round(recall, 4),
        "f1_score":         round(f1, 4),
        "true_positives":   int(tp),
        "false_positives":  int(fp),
        "false_negatives":  int(fn),
        "true_negatives":   int(tn)
    }

    return metrics


# ── PRODUCT 3 VALIDATION ──────────────────────────────────────────────────────

def validate_carbon_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Validate Product 3 — Carbon Stock estimator.

    Metrics:
    - MAE  : Mean Absolute Error in t/ha
    - RMSE : Root Mean Square Error in t/ha
    - R2   : Variance explained (1.0 = perfect)
    - MAPE : Mean Absolute Percentage Error

    Verra VCS requires uncertainty within 90% confidence interval.

    Args:
        model  : Trained XGBRegressor
        X_test : Test features
        y_test : Test labels (agbd in t/ha)
    Returns:
        Dict with validation metrics
    """
    logger.info("=" * 60)
    logger.info("VALIDATING PRODUCT 3 — CARBON STOCK ESTIMATOR")
    logger.info("=" * 60)

    preds = model.predict(X_test)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test - preds) / np.maximum(y_test, 1))) * 100

    # 90% confidence interval (Verra requirement)
    residuals  = y_test - preds
    ci_90_low  = np.percentile(residuals, 5)
    ci_90_high = np.percentile(residuals, 95)

    logger.info(f"MAE   : {mae:.2f} t/ha")
    logger.info(f"RMSE  : {rmse:.2f} t/ha")
    logger.info(f"R2    : {r2:.4f}")
    logger.info(f"MAPE  : {mape:.2f}%")
    logger.info(f"90% CI: [{ci_90_low:.2f}, {ci_90_high:.2f}] t/ha")

    # Verra compliance check
    verra_compliant = mape < 20  # Must be within 20% error for Verra VCS
    if verra_compliant:
        logger.success("Verra VCS compliance: PASSED (MAPE < 20%)")
    else:
        logger.warning("Verra VCS compliance: FAILED (MAPE >= 20%) — model needs improvement")

    metrics = {
        "mae_t_ha":        round(mae, 2),
        "rmse_t_ha":       round(rmse, 2),
        "r2":              round(r2, 4),
        "mape_pct":        round(mape, 2),
        "ci_90_low":       round(ci_90_low, 2),
        "ci_90_high":      round(ci_90_high, 2),
        "verra_compliant": verra_compliant
    }

    return metrics


# ── LOAD AND VALIDATE ALL MODELS ──────────────────────────────────────────────

def validate_all_models(
    forest_test_data:        tuple = None,
    deforestation_test_data: tuple = None,
    carbon_test_data:        tuple = None
) -> dict:
    """
    Load all saved models and validate them on test data.

    Args:
        forest_test_data        : (X_test, y_test) for Product 1
        deforestation_test_data : (X_test, y_test) for Product 2
        carbon_test_data        : (X_test, y_test) for Product 3
    Returns:
        Dict with all validation metrics
    """
    all_metrics = {}

    # Product 1
    if forest_test_data:
        p1_path = os.path.join(MODEL_DIR, "forest_classifier.pkl")
        if os.path.exists(p1_path):
            model = joblib.load(p1_path)
            X_test, y_test = forest_test_data
            all_metrics["product1_forest"] = validate_forest_classifier(model, X_test, y_test)
        else:
            logger.warning(f"Product 1 model not found at {p1_path}")

    # Product 2
    if deforestation_test_data:
        p2_path = os.path.join(MODEL_DIR, "deforestation_model.pkl")
        if os.path.exists(p2_path):
            model = joblib.load(p2_path)
            X_test, y_test = deforestation_test_data
            all_metrics["product2_deforestation"] = validate_deforestation_model(model, X_test, y_test)
        else:
            logger.warning(f"Product 2 model not found at {p2_path}")

    # Product 3
    if carbon_test_data:
        p3_path = os.path.join(MODEL_DIR, "carbon_model.pkl")
        if os.path.exists(p3_path):
            model = joblib.load(p3_path)
            X_test, y_test = carbon_test_data
            all_metrics["product3_carbon"] = validate_carbon_model(model, X_test, y_test)
        else:
            logger.warning(f"Product 3 model not found at {p3_path}")

    return all_metrics


if __name__ == "__main__":
    # Quick test with dummy data
    logger.info("Testing validator with dummy data...")

    # Dummy forest cover test
    from sklearn.ensemble import RandomForestClassifier
    X_dummy = np.random.rand(100, 8)
    y_dummy = np.random.randint(0, 5, 100)
    dummy_model = RandomForestClassifier(n_estimators=10).fit(X_dummy, y_dummy)
    validate_forest_classifier(dummy_model, X_dummy, y_dummy)

    logger.success("validator.py test passed!")