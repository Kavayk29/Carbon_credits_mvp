# src/gee_init.py
# Google Earth Engine initialization and connection module

import ee
import os
from dotenv import load_dotenv
from loguru import logger

# Load environment variables from .env file
load_dotenv()

def initialize_gee():
    """
    Initialize Google Earth Engine with the project ID from .env file.
    Returns True if successful, raises an error if not.
    """
    project_id = os.getenv("GEE_PROJECT")

    if not project_id:
        raise ValueError("GEE_PROJECT not found in .env file. Please add it.")

    try:
        ee.Initialize(project=project_id)
        logger.success(f"GEE initialized successfully | Project: {project_id}")
        return True

    except ee.EEException as e:
        logger.error(f"GEE initialization failed: {e}")
        logger.info("Run 'earthengine authenticate' in terminal to authenticate.")
        raise

def get_boundary(bounds: list) -> ee.Geometry:
    """
    Convert a [west, south, east, north] bounding box to a GEE geometry.
    
    Args:
        bounds: [west, south, east, north] in decimal degrees
    Returns:
        ee.Geometry.Rectangle
    """
    west, south, east, north = bounds
    return ee.Geometry.Rectangle([west, south, east, north])

def get_sentinel2(bounds: list, start_date: str, end_date: str, max_cloud: int = 20) -> ee.ImageCollection:
    """
    Load and filter Sentinel-2 SR image collection for a given area and date range.

    Args:
        bounds: [west, south, east, north]
        start_date: "YYYY-MM-DD"
        end_date: "YYYY-MM-DD"
        max_cloud: Maximum cloud cover percentage (default 20%)
    Returns:
        Filtered ee.ImageCollection
    """
    region = get_boundary(bounds)

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
    )

    count = collection.size().getInfo()
    logger.info(f"Sentinel-2: {count} images found for {start_date} to {end_date}")
    return collection

def get_sentinel1(bounds: list, start_date: str, end_date: str) -> ee.ImageCollection:
    """
    Load and filter Sentinel-1 SAR image collection for a given area and date range.

    Args:
        bounds: [west, south, east, north]
        start_date: "YYYY-MM-DD"
        end_date: "YYYY-MM-DD"
    Returns:
        Filtered ee.ImageCollection (IW mode, VV+VH polarization)
    """
    region = get_boundary(bounds)

    collection = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )

    count = collection.size().getInfo()
    logger.info(f"Sentinel-1: {count} images found for {start_date} to {end_date}")
    return collection

def get_gedi(bounds: list) -> ee.ImageCollection:
    """
    Load GEDI Level 4A above-ground biomass collection for a given area.

    Args:
        bounds: [west, south, east, north]
    Returns:
        Filtered ee.ImageCollection
    """
    region = get_boundary(bounds)

    collection = (
        ee.ImageCollection("LARSE/GEDI/GEDI04_A_002_MONTHLY")
        .filterBounds(region)
        .select("agbd")           # Above Ground Biomass Density (t/ha)
    )

    count = collection.size().getInfo()
    logger.info(f"GEDI: {count} monthly composites found")
    return collection


if __name__ == "__main__":
    # Quick test — run with: python src/gee_init.py
    initialize_gee()
    logger.info("Testing boundary creation...")
    boundary = get_boundary([72, 8, 88, 28])
    logger.info(f"Boundary created: {boundary.getInfo()['type']}")
    logger.success("gee_init.py test passed!")