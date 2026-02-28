# src/feature_engineering.py
# Physics-based feature computation from satellite data

import ee
from loguru import logger
from src.gee_init import initialize_gee

def mask_clouds_s2(image: ee.Image) -> ee.Image:
    """
    Mask clouds in Sentinel-2 images using the QA60 band.
    """
    qa = image.select("QA60")
    cloud_mask = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
    return image.updateMask(cloud_mask).divide(10000)  # Scale to 0-1

def compute_s2_indices(image: ee.Image) -> ee.Image:
    """
    Compute physics-based indices from Sentinel-2 image.
    All features are ratios — consistent globally across all forest types.

    Features computed:
    - NDVI  : Vegetation density
    - EVI   : Vegetation density (does not saturate in dense forest)
    - NDRE  : Chlorophyll content
    - NBR   : Burn/disturbance detection
    - NDWI  : Water detection
    """
    # NDVI — Normalized Difference Vegetation Index
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")

    # EVI — Enhanced Vegetation Index
    evi = image.expression(
        "2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))",
        {
            "NIR":  image.select("B8"),
            "RED":  image.select("B4"),
            "BLUE": image.select("B2")
        }
    ).rename("EVI")

    # NDRE — Normalized Difference Red Edge (chlorophyll)
    ndre = image.normalizedDifference(["B8", "B5"]).rename("NDRE")

    # NBR — Normalized Burn Ratio (fire/disturbance)
    nbr = image.normalizedDifference(["B8", "B12"]).rename("NBR")

    # NDWI — Normalized Difference Water Index
    ndwi = image.normalizedDifference(["B3", "B8"]).rename("NDWI")

    return image.addBands([ndvi, evi, ndre, nbr, ndwi])

def compute_s1_indices(image: ee.Image) -> ee.Image:
    """
    Compute physics-based indices from Sentinel-1 SAR image.

    Features computed:
    - VH_VV_ratio : Canopy structure (globally consistent physics)
    - VH          : Cross-polarization (sensitive to volume scattering / biomass)
    - VV          : Co-polarization (sensitive to surface roughness)
    """
    vh = image.select("VH")
    vv = image.select("VV")

    # VH/VV ratio — canopy architecture physics is the same globally
    vh_vv_ratio = vh.divide(vv).rename("VH_VV_ratio")

    return image.addBands([vh_vv_ratio])

def get_s2_composite(collection: ee.ImageCollection, bounds: list) -> ee.Image:
    """
    Create a median composite from Sentinel-2 collection.
    Median reduces cloud artifacts and noise.

    Args:
        collection: Filtered Sentinel-2 ImageCollection
        bounds: [west, south, east, north]
    Returns:
        Single ee.Image with all indices computed
    """
    region = ee.Geometry.Rectangle(bounds)

    composite = (
        collection
        .map(mask_clouds_s2)
        .map(compute_s2_indices)
        .median()
        .clip(region)
    )

    logger.info("Sentinel-2 median composite created with indices: NDVI, EVI, NDRE, NBR, NDWI")
    return composite

def get_s1_composite(collection: ee.ImageCollection, bounds: list) -> ee.Image:
    """
    Create a median composite from Sentinel-1 collection.

    Args:
        collection: Filtered Sentinel-1 ImageCollection
        bounds: [west, south, east, north]
    Returns:
        Single ee.Image with SAR indices computed
    """
    region = ee.Geometry.Rectangle(bounds)

    composite = (
        collection
        .map(compute_s1_indices)
        .median()
        .clip(region)
    )

    logger.info("Sentinel-1 median composite created with indices: VH, VV, VH_VV_ratio")
    return composite

def get_combined_features(s2_composite: ee.Image, s1_composite: ee.Image) -> ee.Image:
    """
    Combine Sentinel-2 and Sentinel-1 features into a single image.
    This is the feature stack that goes into the ML models.

    Final feature bands:
    S2: NDVI, EVI, NDRE, NBR, NDWI
    S1: VH, VV, VH_VV_ratio

    Args:
        s2_composite: Sentinel-2 composite with indices
        s1_composite: Sentinel-1 composite with indices
    Returns:
        Combined ee.Image with 8 feature bands
    """
    s2_bands = s2_composite.select(["NDVI", "EVI", "NDRE", "NBR", "NDWI"])
    s1_bands = s1_composite.select(["VH", "VV", "VH_VV_ratio"])

    combined = s2_bands.addBands(s1_bands)
    logger.info("Combined feature stack: NDVI, EVI, NDRE, NBR, NDWI, VH, VV, VH_VV_ratio")
    return combined


if __name__ == "__main__":
    # Quick test
    from src.gee_init import get_sentinel2, get_sentinel1

    initialize_gee()

    bounds = [72, 8, 88, 28]  # South Asia
    start  = "2023-01-01"
    end    = "2023-12-31"

    s2 = get_sentinel2(bounds, start, end)
    s1 = get_sentinel1(bounds, start, end)

    s2_comp = get_s2_composite(s2, bounds)
    s1_comp = get_s1_composite(s1, bounds)

    features = get_combined_features(s2_comp, s1_comp)

    logger.info(f"Feature bands: {features.bandNames().getInfo()}")
    logger.success("feature_engineering.py test passed!")