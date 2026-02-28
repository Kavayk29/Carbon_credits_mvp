# main.py
# Master runner — runs the full Carbon Credit MRV pipeline

import argparse
from loguru import logger
from src.gee_init import initialize_gee
from src.product1_forest import run_product1_pipeline, generate_forest_report
from src.product2_deforestation import run_product2_pipeline, check_deforestation_alert
from src.product3_carbon import run_product3_pipeline, estimate_carbon_for_area
from src.exporter import (
    generate_forest_cover_report,
    generate_deforestation_report,
    generate_carbon_report
)


# ── DEFAULT PROJECT SETTINGS ──────────────────────────────────────────────────
# Change these for each new forest project

DEFAULT_PROJECT_NAME = "Karnataka Forest Project"
DEFAULT_BOUNDS       = [77, 12, 78, 13]   # [west, south, east, north]
DEFAULT_START_DATE   = "2023-01-01"
DEFAULT_END_DATE     = "2023-12-31"
DEFAULT_BEFORE_START = "2022-01-01"
DEFAULT_BEFORE_END   = "2022-12-31"


# ── PIPELINE RUNNERS ──────────────────────────────────────────────────────────

def run_product1(bounds: list, start_date: str, end_date: str,
                 project_name: str, training_csv: str = None):
    """
    Run Product 1 — Forest Cover & Health Mapping.

    If training_csv is provided: trains model + generates report
    If not: starts GEE sampling and exports to Google Drive
    """
    logger.info("Starting Product 1 — Forest Cover & Health Mapping")

    if training_csv:
        # Full pipeline with training
        run_product1_pipeline(
            training_csv=training_csv,
            bounds=bounds,
            start_date=start_date,
            end_date=end_date
        )
    else:
        # Just generate forest report using NDVI thresholds
        report = generate_forest_report(bounds, start_date, end_date)
        path   = generate_forest_cover_report(report, project_name, bounds)
        logger.success(f"Product 1 complete — report saved: {path}")
        return report


def run_product2(bounds: list,
                 before_start: str, before_end: str,
                 after_start: str,  after_end: str,
                 project_name: str, training_csv: str = None):
    """
    Run Product 2 — Deforestation Alert System.

    If training_csv is provided: trains model + runs alert check
    If not: runs rule-based dual sensor alert check directly
    """
    logger.info("Starting Product 2 — Deforestation Alert System")

    alert = check_deforestation_alert(
        bounds,
        before_start, before_end,
        after_start,  after_end
    )
    path = generate_deforestation_report(alert, project_name)
    logger.success(f"Product 2 complete — report saved: {path}")
    return alert


def run_product3(bounds: list, start_date: str, end_date: str,
                 project_name: str, training_csv: str = None):
    """
    Run Product 3 — Carbon Stock Estimation.

    If training_csv is provided: trains model + estimates carbon
    If not: estimates carbon using GEDI data directly
    """
    logger.info("Starting Product 3 — Carbon Stock Estimation")

    report = estimate_carbon_for_area(bounds, start_date, end_date)
    path   = generate_carbon_report(report, project_name)
    logger.success(f"Product 3 complete — report saved: {path}")
    return report


def run_full_pipeline(bounds: list, project_name: str,
                      start_date: str, end_date: str,
                      before_start: str, before_end: str,
                      p1_csv: str = None,
                      p2_csv: str = None,
                      p3_csv: str = None):
    """
    Run the complete MRV pipeline — all 3 products in sequence.

    Args:
        bounds       : [west, south, east, north]
        project_name : Name of the forest project
        start_date   : Current monitoring period start
        end_date     : Current monitoring period end
        before_start : Previous period start (for deforestation comparison)
        before_end   : Previous period end
        p1_csv       : Path to Product 1 training CSV (optional)
        p2_csv       : Path to Product 2 training CSV (optional)
        p3_csv       : Path to Product 3 training CSV (optional)
    """
    logger.info("=" * 60)
    logger.info("CARBON CREDIT MRV SYSTEM — FULL PIPELINE")
    logger.info(f"Project : {project_name}")
    logger.info(f"Bounds  : {bounds}")
    logger.info(f"Period  : {start_date} to {end_date}")
    logger.info("=" * 60)

    results = {}

    # Product 1 — Forest Cover
    logger.info("\n--- PRODUCT 1 ---")
    results["forest_cover"] = run_product1(
        bounds, start_date, end_date, project_name, p1_csv
    )

    # Product 2 — Deforestation Alert
    logger.info("\n--- PRODUCT 2 ---")
    results["deforestation"] = run_product2(
        bounds,
        before_start, before_end,
        start_date,   end_date,
        project_name, p2_csv
    )

    # Product 3 — Carbon Stock
    logger.info("\n--- PRODUCT 3 ---")
    results["carbon_stock"] = run_product3(
        bounds, start_date, end_date, project_name, p3_csv
    )

    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE — SUMMARY")
    logger.info("=" * 60)

    if results.get("forest_cover"):
        fc = results["forest_cover"]
        logger.info(f"Forest Cover     : {fc.get('forest_cover_pct', 'N/A')}%")

    if results.get("deforestation"):
        alert = results["deforestation"]
        status = "ALERT FIRED" if alert.get("alert_fired") else "NO ALERT"
        logger.info(f"Deforestation    : {status} — {alert.get('alerted_area_ha', 0)} ha")

    if results.get("carbon_stock"):
        cs = results["carbon_stock"]
        logger.info(f"Credits Issued   : {cs.get('credits_issued_tCO2e', 0):,.2f} tCO2e")

    logger.info("=" * 60)
    logger.success("All reports saved to outputs/ folder")

    return results


# ── CLI INTERFACE ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Carbon Credit MRV System — Satellite-Based Forest Monitoring"
    )

    parser.add_argument(
        "--product", type=str, default="all",
        choices=["all", "p1", "p2", "p3"],
        help="Which product to run: all, p1 (forest), p2 (deforestation), p3 (carbon)"
    )
    parser.add_argument(
        "--project",  type=str, default=DEFAULT_PROJECT_NAME,
        help="Name of the forest project"
    )
    parser.add_argument(
        "--bounds", type=float, nargs=4,
        default=DEFAULT_BOUNDS,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="Bounding box: west south east north"
    )
    parser.add_argument(
        "--start",  type=str, default=DEFAULT_START_DATE,
        help="Start date YYYY-MM-DD"
    )
    parser.add_argument(
        "--end",    type=str, default=DEFAULT_END_DATE,
        help="End date YYYY-MM-DD"
    )
    parser.add_argument(
        "--before-start", type=str, default=DEFAULT_BEFORE_START,
        help="Before period start date (Product 2)"
    )
    parser.add_argument(
        "--before-end",   type=str, default=DEFAULT_BEFORE_END,
        help="Before period end date (Product 2)"
    )
    parser.add_argument(
        "--p1-csv", type=str, default=None,
        help="Path to Product 1 training CSV"
    )
    parser.add_argument(
        "--p2-csv", type=str, default=None,
        help="Path to Product 2 training CSV"
    )
    parser.add_argument(
        "--p3-csv", type=str, default=None,
        help="Path to Product 3 training CSV"
    )

    return parser.parse_args()


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Initialize GEE
    initialize_gee()

    # Parse CLI arguments
    args = parse_args()

    bounds = list(args.bounds)

    if args.product == "all":
        run_full_pipeline(
            bounds       = bounds,
            project_name = args.project,
            start_date   = args.start,
            end_date     = args.end,
            before_start = args.before_start,
            before_end   = args.before_end,
            p1_csv       = args.p1_csv,
            p2_csv       = args.p2_csv,
            p3_csv       = args.p3_csv
        )

    elif args.product == "p1":
        run_product1(bounds, args.start, args.end, args.project, args.p1_csv)

    elif args.product == "p2":
        run_product2(
            bounds,
            args.before_start, args.before_end,
            args.start,        args.end,
            args.project,      args.p2_csv
        )

    elif args.product == "p3":
        run_product3(bounds, args.start, args.end, args.project, args.p3_csv)