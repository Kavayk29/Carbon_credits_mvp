# src/exporter.py
# Output generation — GeoTIFF and report export for all 3 products

import ee
import os
import json
import pandas as pd
from datetime import datetime
from loguru import logger
from src.gee_init import initialize_gee, get_boundary
from configs.config import OUTPUT_DIR


# ── GEOTIFF EXPORT ────────────────────────────────────────────────────────────

def export_image_to_drive(image: ee.Image, filename: str,
                           bounds: list, scale: int = 100):
    """
    Export a GEE image as GeoTIFF to Google Drive.
    Used for exporting forest cover maps, deforestation alerts etc.

    Args:
        image    : ee.Image to export
        filename : Output filename (without extension)
        bounds   : [west, south, east, north]
        scale    : Pixel size in meters (default 100m)
    """
    region = get_boundary(bounds)

    task = ee.batch.Export.image.toDrive(
        image=image,
        description=filename,
        folder="carbon_credit_mrv",
        fileNamePrefix=filename,
        region=region,
        scale=scale,
        crs="EPSG:4326",
        fileFormat="GeoTIFF",
        maxPixels=1e10
    )
    task.start()
    logger.success(f"GeoTIFF export started: '{filename}' → Google Drive/carbon_credit_mrv/")
    logger.info("Track progress: https://code.earthengine.google.com/tasks")


def export_table_to_drive(collection: ee.FeatureCollection, filename: str):
    """
    Export a GEE FeatureCollection as CSV to Google Drive.

    Args:
        collection : ee.FeatureCollection to export
        filename   : Output filename (without extension)
    """
    task = ee.batch.Export.table.toDrive(
        collection=collection,
        description=filename,
        folder="carbon_credit_mrv",
        fileFormat="CSV"
    )
    task.start()
    logger.success(f"CSV export started: '{filename}' → Google Drive/carbon_credit_mrv/")
    logger.info("Track progress: https://code.earthengine.google.com/tasks")


# ── REPORT GENERATION ─────────────────────────────────────────────────────────

def generate_forest_cover_report(forest_report: dict, project_name: str,
                                  bounds: list) -> str:
    """
    Generate a formatted forest cover report (Product 1).
    Saves as JSON and text file in outputs/ folder.

    Args:
        forest_report : Dict from product1_forest.generate_forest_report()
        project_name  : Name of the forest project
        bounds        : [west, south, east, north]
    Returns:
        Path to saved report
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_date = datetime.now().strftime("%B %d, %Y")

    report = {
        "report_type":    "Forest Cover & Health Mapping",
        "standard":       "Satellite-Based MRV System v1.0",
        "project_name":   project_name,
        "report_date":    report_date,
        "bounds":         bounds,
        "results":        forest_report
    }

    # Save JSON
    json_path = os.path.join(OUTPUT_DIR, f"forest_cover_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # Save human readable text report
    txt_path = os.path.join(OUTPUT_DIR, f"forest_cover_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("FOREST COVER & HEALTH MAPPING REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(f"Project      : {project_name}\n")
        f.write(f"Report Date  : {report_date}\n")
        f.write(f"Bounds       : {bounds}\n")
        f.write("-" * 60 + "\n")
        f.write("RESULTS\n")
        f.write("-" * 60 + "\n")
        f.write(f"Total Area          : {forest_report.get('total_area_ha', 0):,.2f} ha\n")
        f.write(f"Forest Cover        : {forest_report.get('forest_cover_pct', 0):.2f}%\n")
        f.write(f"Dense Forest        : {forest_report.get('dense_forest_ha', 0):,.2f} ha ({forest_report.get('dense_forest_pct', 0):.2f}%)\n")
        f.write(f"Moderate Forest     : {forest_report.get('moderate_forest_ha', 0):,.2f} ha ({forest_report.get('moderate_forest_pct', 0):.2f}%)\n")
        f.write(f"Sparse/Degraded     : {forest_report.get('degraded_forest_ha', 0):,.2f} ha ({forest_report.get('degraded_pct', 0):.2f}%)\n")
        f.write(f"Non-Forest          : {forest_report.get('non_forest_ha', 0):,.2f} ha ({forest_report.get('non_forest_pct', 0):.2f}%)\n")
        f.write("=" * 60 + "\n")

    logger.success(f"Forest cover report saved: {txt_path}")
    return txt_path


def generate_deforestation_report(alert: dict, project_name: str) -> str:
    """
    Generate a formatted deforestation alert report (Product 2).
    Saves as JSON and text file in outputs/ folder.

    Args:
        alert        : Dict from product2_deforestation.check_deforestation_alert()
        project_name : Name of the forest project
    Returns:
        Path to saved report
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_date = datetime.now().strftime("%B %d, %Y")

    report = {
        "report_type":  "Deforestation Alert Report",
        "standard":     "Satellite-Based MRV System v1.0",
        "project_name": project_name,
        "report_date":  report_date,
        "alert":        alert
    }

    # Save JSON
    json_path = os.path.join(OUTPUT_DIR, f"deforestation_alert_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # Save text report
    txt_path = os.path.join(OUTPUT_DIR, f"deforestation_alert_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("DEFORESTATION ALERT REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(f"Project      : {project_name}\n")
        f.write(f"Report Date  : {report_date}\n")
        f.write("-" * 60 + "\n")
        f.write("ALERT STATUS\n")
        f.write("-" * 60 + "\n")
        status = "ALERT FIRED" if alert.get("alert_fired") else " NO ALERT"
        f.write(f"Status              : {status}\n")
        f.write(f"Affected Area       : {alert.get('alerted_area_ha', 0):,.2f} ha\n")
        f.write(f"Before Period       : {alert.get('before_period', 'N/A')}\n")
        f.write(f"After Period        : {alert.get('after_period', 'N/A')}\n")
        f.write(f"SAR Threshold       : {alert.get('sar_threshold', 'N/A')} dB\n")
        f.write(f"NDVI Threshold      : {alert.get('ndvi_threshold', 'N/A')}\n")
        f.write("=" * 60 + "\n")

    logger.success(f"Deforestation alert report saved: {txt_path}")
    return txt_path


def generate_carbon_report(carbon_report: dict, project_name: str) -> str:
    """
    Generate a Verra VCS formatted carbon stock report (Product 3).
    Saves as JSON and text file in outputs/ folder.

    Args:
        carbon_report : Dict from product3_carbon.estimate_carbon_for_area()
        project_name  : Name of the forest project
    Returns:
        Path to saved report
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_date = datetime.now().strftime("%B %d, %Y")

    report = {
        "report_type":  "Carbon Stock Estimation Report",
        "standard":     "Verra VCS / IPCC 2006",
        "project_name": project_name,
        "report_date":  report_date,
        "results":      carbon_report
    }

    # Save JSON
    json_path = os.path.join(OUTPUT_DIR, f"carbon_stock_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # Save Verra VCS formatted text report
    txt_path = os.path.join(OUTPUT_DIR, f"carbon_stock_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("CARBON STOCK ESTIMATION REPORT\n")
        f.write("Standard: Verra VCS / IPCC 2006\n")
        f.write("=" * 60 + "\n")
        f.write(f"Project      : {project_name}\n")
        f.write(f"Report Date  : {report_date}\n")
        f.write(f"Bounds       : {carbon_report.get('bounds', 'N/A')}\n")
        f.write(f"Period       : {carbon_report.get('start_date')} to {carbon_report.get('end_date')}\n")
        f.write("-" * 60 + "\n")
        f.write("BIOMASS CALCULATIONS (IPCC 2006)\n")
        f.write("-" * 60 + "\n")
        f.write(f"Total Area              : {carbon_report.get('area_ha', 0):,.2f} ha\n")
        f.write(f"AGB Density             : {carbon_report.get('agb_t_ha', 0):,.2f} t/ha\n")
        f.write(f"Above Ground Biomass    : {carbon_report.get('agb_total_tonnes', 0):,.2f} tonnes\n")
        f.write(f"Below Ground Biomass    : {carbon_report.get('bgb_total_tonnes', 0):,.2f} tonnes\n")
        f.write(f"Total Biomass           : {carbon_report.get('total_biomass_tonnes', 0):,.2f} tonnes\n")
        f.write("-" * 60 + "\n")
        f.write("CARBON CALCULATIONS\n")
        f.write("-" * 60 + "\n")
        f.write(f"Carbon Stock            : {carbon_report.get('carbon_stock_tonnes', 0):,.2f} tonnes C\n")
        f.write(f"CO2 Equivalent          : {carbon_report.get('co2_equivalent_tCO2e', 0):,.2f} tCO2e\n")
        f.write(f"Buffer Pool (15%)       : {carbon_report.get('buffer_pool_tCO2e', 0):,.2f} tCO2e\n")
        f.write("-" * 60 + "\n")
        f.write("CREDITS\n")
        f.write("-" * 60 + "\n")
        f.write(f"Credits Issued          : {carbon_report.get('credits_issued_tCO2e', 0):,.2f} tCO2e\n")
        f.write("=" * 60 + "\n")
        f.write("Note: Each credit = 1 tonne CO2 equivalent stored\n")
        f.write("=" * 60 + "\n")

    logger.success(f"Carbon stock report saved: {txt_path}")
    return txt_path


if __name__ == "__main__":
    initialize_gee()

    # Quick test with dummy data
    logger.info("Testing exporter with dummy reports...")

    dummy_forest = {
        "total_area_ha": 10000,
        "dense_forest_ha": 4500,
        "moderate_forest_ha": 2000,
        "degraded_forest_ha": 1500,
        "non_forest_ha": 2000,
        "forest_cover_pct": 65.0,
        "dense_forest_pct": 45.0,
        "moderate_forest_pct": 20.0,
        "degraded_pct": 15.0,
        "non_forest_pct": 20.0
    }

    dummy_alert = {
        "alert_fired": True,
        "alerted_area_ha": 125.5,
        "before_period": "2022-01-01 to 2022-12-31",
        "after_period": "2023-01-01 to 2023-12-31",
        "sar_threshold": -5.0,
        "ndvi_threshold": -0.25
    }

    dummy_carbon = {
        "area_ha": 10000,
        "agb_t_ha": 150.0,
        "agb_total_tonnes": 1500000,
        "bgb_total_tonnes": 390000,
        "total_biomass_tonnes": 1890000,
        "carbon_stock_tonnes": 888300,
        "co2_equivalent_tCO2e": 3260061,
        "buffer_pool_tCO2e": 489009,
        "credits_issued_tCO2e": 2771052,
        "bounds": [77, 12, 78, 13],
        "start_date": "2023-01-01",
        "end_date": "2023-12-31"
    }

    generate_forest_cover_report(dummy_forest, "Test Forest Project", [77, 12, 78, 13])
    generate_deforestation_report(dummy_alert, "Test Forest Project")
    generate_carbon_report(dummy_carbon, "Test Forest Project")

    logger.success("exporter.py test passed!")