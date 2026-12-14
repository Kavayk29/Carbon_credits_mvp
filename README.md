# Carbon Credit MRV Pipeline

Estimates forest cover, deforestation and stored carbon for an area you choose, from free satellite data, using Google Earth Engine. MRV stands for *measurement, reporting and verification*, the evidence a carbon credit project has to provide.

> **Status:** MVP. The pipeline and training code are complete, but no trained models or accuracy results are published here yet. Its estimates are not verified carbon credits.

## What it produces

| Product | Input | Method | Output |
| --- | --- | --- | --- |
| **P1: Forest cover** | Sentinel-2, Sentinel-1 | NDVI thresholds, or a Random Forest trained on ESA WorldCover labels | Hectares of dense, moderate and sparse forest |
| **P2: Deforestation alerts** | Before and after images | NDVI and radar drop checks; XGBoost training on Hansen forest-loss labels | Alert report |
| **P3: Carbon stock** | GEDI lidar biomass | IPCC conversion factors; XGBoost biomass model training | Tonnes of CO₂e |

## How carbon is calculated

```
total biomass = above-ground biomass × 1.26     (adds below-ground biomass)
carbon        = total biomass × 0.47
CO₂e          = carbon × 3.67
```

GEDI only measures between about 52°N and 52°S, so carbon estimates don't work further north or south.

A 15% buffer is set aside to keep estimates conservative. Every constant is in `configs/config.py`.

## Features

Eight bands per pixel: NDVI, EVI, NDRE, NBR and NDWI from Sentinel-2, and VH, VV and their ratio from Sentinel-1. Radar sees through cloud, which matters in tropical forests.

Training data is sampled from six regions: the Amazon, India, the Congo Basin, Western Europe, Canada and Borneo/Sumatra. Train and test sets are split by **spatial blocks**, so neighbouring pixels can't leak between them.

## Run it

You need a Google Earth Engine account and project.

```bash
pip install -r requirements.txt
earthengine authenticate
echo "GEE_PROJECT=your-project-id" > .env

# All three products for the default area in Karnataka
python main.py

# Forest cover for your own area: west south east north
python main.py --product p1 --project "My forest" --bounds 77 12 78 13 --start 2023-01-01 --end 2023-12-31
```

Reports are saved to `outputs/` as JSON and text.

## Structure

```
main.py                        command-line entry point
configs/config.py              thresholds, constants and training regions
src/gee_init.py                Earth Engine connection and data loading
src/feature_engineering.py     cloud masking, indices and composites
src/data_sampling.py           sampling and spatial block split
src/product1_forest.py         forest cover
src/product2_deforestation.py  deforestation alerts
src/product3_carbon.py         biomass and CO₂e
src/validator.py               evaluation metrics
src/exporter.py                reports and GeoTIFF export
```
