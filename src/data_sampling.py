# src/data_sampling.py
# Global stratified sampling for all 3 products

import ee
import numpy as np
import pandas as pd
from loguru import logger
from src.gee_init import initialize_gee, get_boundary, get_sentinel2, get_sentinel1, get_gedi
from src.feature_engineering import get_s2_composite, get_s1_composite, get_combined_features
from configs.config import (
    TRAINING_ZONES,
    SAMPLES_PER_ZONE_FOREST,
    SAMPLES_PER_ZONE_DEFORESTATION,
    SAMPLES_PER_ZONE_CARBON,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO
)


# ── PRODUCT 1 — FOREST COVER SAMPLING ────────────────────────────────────────

def sample_forest_cover_zone(zone_key: str, zone_info: dict) -> ee.FeatureCollection:
    """
    Sample pixels for Product 1 — Forest Cover classification.

    Features : NDVI, EVI, NDRE, NBR, NDWI, VH, VV, VH_VV_ratio
    Label     : ESA WorldCover 2021 land class per pixel
                10=Tree cover, 20=Shrubland, 30=Grassland,
                40=Cropland, 50=Built-up, 60=Bare, 80=Water

    Args:
        zone_key  : Zone identifier from config
        zone_info : Dict with bounds, name from config
    Returns:
        ee.FeatureCollection with features + label
    """
    logger.info(f"[Product 1] Sampling forest cover — {zone_info['name']}")

    bounds = zone_info["bounds"]
    region = get_boundary(bounds)

    # Satellite composites — full year 2021 to match WorldCover
    s2_col  = get_sentinel2(bounds, "2021-01-01", "2021-12-31")
    s1_col  = get_sentinel1(bounds, "2021-01-01", "2021-12-31")
    s2_comp = get_s2_composite(s2_col, bounds)
    s1_comp = get_s1_composite(s1_col, bounds)
    features = get_combined_features(s2_comp, s1_comp)

    # ESA WorldCover 2021 — land cover label
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")

    # Stack features + label into one image
    stack = features.addBands(worldcover.rename("label"))

    # Stratified sample — equal samples per land cover class
    samples = stack.stratifiedSample(
        numPoints=SAMPLES_PER_ZONE_FOREST,
        classBand="label",
        region=region,
        scale=100,
        seed=42,
        geometries=True
    )

    logger.success(f"[Product 1] {zone_info['name']} sampling complete")
    return samples


def sample_all_forest_cover() -> ee.FeatureCollection:
    """
    Sample forest cover data from all 6 global zones.
    Total target: ~1.2M samples (200K x 6 zones)
    """
    logger.info("[Product 1] Starting global forest cover sampling...")
    all_samples = None

    for zone_key, zone_info in TRAINING_ZONES.items():
        zone_samples = sample_forest_cover_zone(zone_key, zone_info)
        all_samples = zone_samples if all_samples is None else all_samples.merge(zone_samples)

    total = all_samples.size().getInfo()
    logger.success(f"[Product 1] Global sampling complete — total samples: {total}")
    return all_samples


# ── PRODUCT 2 — DEFORESTATION SAMPLING ───────────────────────────────────────

def sample_deforestation_zone(zone_key: str, zone_info: dict) -> ee.FeatureCollection:
    """
    Sample pixel pairs for Product 2 — Deforestation detection.

    Strategy  : Use Hansen Global Forest Change dataset to find pixels
                where forest loss occurred. Sample equal numbers of
                loss (1) and no-loss (0) pixels to balance classes.

    Features  : NDVI/SAR change between before and after images
                - before_NDVI, after_NDVI, delta_NDVI
                - before_VH,   after_VH,   delta_VH
                - before_VV,   after_VV,   delta_VV
    Label     : 1 = deforestation occurred | 0 = no change

    Args:
        zone_key  : Zone identifier from config
        zone_info : Dict with bounds, name from config
    Returns:
        ee.FeatureCollection with change features + label
    """
    logger.info(f"[Product 2] Sampling deforestation — {zone_info['name']}")

    bounds = zone_info["bounds"]
    region = get_boundary(bounds)

    # Hansen Global Forest Change — forest loss year (1=2001, 20=2020 etc.)
    hansen = ee.Image("UMD/hansen/global_forest_change_2023_v1_11")
    loss_year = hansen.select("lossyear")   # 0 = no loss, 1-23 = year of loss
    loss_mask = loss_year.gt(0)             # 1 where loss occurred

    # Use 2020 as the reference loss year (year value = 20)
    target_year = 20
    loss_in_year = loss_year.eq(target_year)

    # BEFORE image — 2019 (one year before loss)
    s2_before = get_sentinel2(bounds, "2019-01-01", "2019-12-31")
    s1_before = get_sentinel1(bounds, "2019-01-01", "2019-12-31")
    before_comp = get_combined_features(
        get_s2_composite(s2_before, bounds),
        get_s1_composite(s1_before, bounds)
    )

    # AFTER image — 2020 (year of loss)
    s2_after = get_sentinel2(bounds, "2020-01-01", "2020-12-31")
    s1_after = get_sentinel1(bounds, "2020-01-01", "2020-12-31")
    after_comp = get_combined_features(
        get_s2_composite(s2_after, bounds),
        get_s1_composite(s1_after, bounds)
    )

    # Compute change features (delta = after - before)
    delta = after_comp.subtract(before_comp).rename(
        ["delta_NDVI", "delta_EVI", "delta_NDRE",
         "delta_NBR",  "delta_NDWI","delta_VH",
         "delta_VV",   "delta_VH_VV"]
    )

    # Rename before/after bands
    before_named = before_comp.rename(
        ["before_NDVI", "before_EVI", "before_NDRE",
         "before_NBR",  "before_NDWI","before_VH",
         "before_VV",   "before_VH_VV"]
    )
    after_named = after_comp.rename(
        ["after_NDVI", "after_EVI", "after_NDRE",
         "after_NBR",  "after_NDWI","after_VH",
         "after_VV",   "after_VH_VV"]
    )

    # Stack all features + label
    stack = before_named.addBands(after_named).addBands(delta) \
                        .addBands(loss_in_year.rename("label"))

    # Stratified sample — equal loss and no-loss pixels
    samples = stack.stratifiedSample(
        numPoints=SAMPLES_PER_ZONE_DEFORESTATION,
        classBand="label",
        region=region,
        scale=100,
        seed=42,
        geometries=True
    )

    logger.success(f"[Product 2] {zone_info['name']} sampling complete")
    return samples


def sample_all_deforestation() -> ee.FeatureCollection:
    """
    Sample deforestation data from all 6 global zones.
    Total target: ~200K pairs (33K x 6 zones)
    """
    logger.info("[Product 2] Starting global deforestation sampling...")
    all_samples = None

    for zone_key, zone_info in TRAINING_ZONES.items():
        zone_samples = sample_deforestation_zone(zone_key, zone_info)
        all_samples = zone_samples if all_samples is None else all_samples.merge(zone_samples)

    total = all_samples.size().getInfo()
    logger.success(f"[Product 2] Global sampling complete — total samples: {total}")
    return all_samples


# ── PRODUCT 3 — CARBON STOCK SAMPLING ────────────────────────────────────────

def sample_carbon_stock_zone(zone_key: str, zone_info: dict) -> ee.FeatureCollection:
    """
    Sample pixels for Product 3 — Carbon Stock estimation.

    Features : NDVI, EVI, NDRE, NBR, NDWI, VH, VV, VH_VV_ratio
    Label    : GEDI Level 4A agbd — Above Ground Biomass Density (t/ha)
               This is the direct physical measurement from NASA LiDAR.
               Carbon = agbd x 1.26 x 0.47 x 3.67 x 0.85 (IPCC constants)

    Args:
        zone_key  : Zone identifier from config
        zone_info : Dict with bounds, name from config
    Returns:
        ee.FeatureCollection with features + biomass label
    """
    logger.info(f"[Product 3] Sampling carbon stock — {zone_info['name']}")

    bounds = zone_info["bounds"]
    region = get_boundary(bounds)

    # Satellite composites — 2020 to match GEDI coverage
    s2_col  = get_sentinel2(bounds, "2020-01-01", "2020-12-31")
    s1_col  = get_sentinel1(bounds, "2020-01-01", "2020-12-31")
    s2_comp = get_s2_composite(s2_col, bounds)
    s1_comp = get_s1_composite(s1_col, bounds)
    features = get_combined_features(s2_comp, s1_comp)

    # GEDI Level 4A — Above Ground Biomass Density label
    gedi = (
        ee.ImageCollection("LARSE/GEDI/GEDI04_A_002_MONTHLY")
        .filterBounds(region)
        .filterDate("2020-01-01", "2021-12-31")
        .select("agbd")
        .mean()                         # Mean biomass across available months
        .clip(region)
    )

    # Only keep pixels where GEDI has valid data (agbd > 0)
    gedi_valid = gedi.updateMask(gedi.gt(0))

    # Stack features + label
    stack = features.addBands(gedi_valid.rename("label"))

    # Random sample from pixels with valid GEDI data
    samples = stack.sample(
        region=region,
        scale=100,
        numPixels=SAMPLES_PER_ZONE_CARBON,
        seed=42,
        geometries=True
    )

    logger.success(f"[Product 3] {zone_info['name']} sampling complete")
    return samples


def sample_all_carbon_stock() -> ee.FeatureCollection:
    """
    Sample carbon stock data from all 6 global zones.
    Total target: ~500K samples (83K x 6 zones)
    """
    logger.info("[Product 3] Starting global carbon stock sampling...")
    all_samples = None

    for zone_key, zone_info in TRAINING_ZONES.items():
        zone_samples = sample_carbon_stock_zone(zone_key, zone_info)
        all_samples = zone_samples if all_samples is None else all_samples.merge(zone_samples)

    total = all_samples.size().getInfo()
    logger.success(f"[Product 3] Global sampling complete — total samples: {total}")
    return all_samples


# ── SPATIAL BLOCK SPLIT ───────────────────────────────────────────────────────

def spatial_block_split(df: pd.DataFrame, block_size_deg: float = 0.5) -> pd.DataFrame:
    """
    Split data into train/val/test using spatial blocks (~50km x 50km).
    Prevents spatial overfitting — nearby pixels look too similar.

    Args:
        df             : DataFrame with 'longitude' and 'latitude' columns
        block_size_deg : Block size in degrees (0.5 deg ≈ 55km at equator)
    Returns:
        DataFrame with added 'split' column: 'train', 'val', or 'test'
    """
    logger.info("Applying spatial block split...")

    df["block_x"]  = (df["longitude"] // block_size_deg).astype(int)
    df["block_y"]  = (df["latitude"]  // block_size_deg).astype(int)
    df["block_id"] = df["block_x"].astype(str) + "_" + df["block_y"].astype(str)

    unique_blocks = df["block_id"].unique()
    np.random.seed(42)
    np.random.shuffle(unique_blocks)

    n       = len(unique_blocks)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    train_blocks = set(unique_blocks[:n_train])
    val_blocks   = set(unique_blocks[n_train:n_train + n_val])

    def assign_split(block_id):
        if block_id in train_blocks:   return "train"
        elif block_id in val_blocks:   return "val"
        else:                          return "test"

    df["split"] = df["block_id"].apply(assign_split)

    counts = df["split"].value_counts()
    logger.info(f"Train: {counts.get('train',0)} | Val: {counts.get('val',0)} | Test: {counts.get('test',0)}")
    logger.success("Spatial block split complete")
    return df


# ── EXPORT TO GOOGLE DRIVE ────────────────────────────────────────────────────

def export_to_drive(samples: ee.FeatureCollection, filename: str):
    """
    Export sampled FeatureCollection to Google Drive as CSV.
    Runs as a GEE batch task — check progress at code.earthengine.google.com

    Args:
        samples  : ee.FeatureCollection to export
        filename : Output filename (without extension)
    """
    task = ee.batch.Export.table.toDrive(
        collection=samples,
        description=filename,
        fileFormat="CSV",
        folder="carbon_credit_mvp"
    )
    task.start()
    logger.success(f"Export started: '{filename}' → Google Drive/carbon_credit_mvp/")
    logger.info("Track progress: https://code.earthengine.google.com/tasks")


# ── QUICK TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    initialize_gee()

    # Small test area near Bangalore
    test_zone = {
        "name": "Bangalore Test",
        "bounds": [77, 12, 78, 13]
    }

    logger.info("Testing Product 1 sampler...")
    p1 = sample_forest_cover_zone("tropical_dry", test_zone)
    logger.info(f"Product 1 samples: {p1.size().getInfo()}")

    logger.info("Testing Product 2 sampler...")
    p2 = sample_deforestation_zone("tropical_dry", test_zone)
    logger.info(f"Product 2 samples: {p2.size().getInfo()}")

    logger.info("Testing Product 3 sampler...")
    p3 = sample_carbon_stock_zone("tropical_dry", test_zone)
    logger.info(f"Product 3 samples: {p3.size().getInfo()}")

    logger.success("data_sampling.py test passed!")