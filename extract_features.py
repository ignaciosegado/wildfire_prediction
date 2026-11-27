import ee
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 1. Initialize Google Earth Engine
EE_PROJECT = "primeval-stack-337111"
ee.Initialize(project=EE_PROJECT)

# Iberian Peninsula bounding box (mainland Spain & Portugal)
IBERIA_ROI = ee.Geometry.Rectangle([-9.6, 35.9, 3.4, 43.8])


def mask_s2_clouds_scl(image: ee.Image) -> ee.Image:
    """Masks clouds, cloud shadows, cirrus, and snow using Sentinel-2 SCL band."""
    scl = image.select("SCL")
    # Exclude: 3 (Cloud shadows), 8 (Cloud medium prob), 9 (Cloud high prob), 10 (Thin cirrus), 11 (Snow)
    clear_mask = (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    return image.updateMask(clear_mask).divide(10000.0)


def add_spectral_indices(image: ee.Image) -> ee.Image:
    """Computes physical fuel and moisture indices from Sentinel-2 surface reflectance."""
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndmi = image.normalizedDifference(["B8", "B11"]).rename("NDMI")
    nbr = image.normalizedDifference(["B8", "B12"]).rename("NBR")
    return image.addBands([ndvi, ndmi, nbr])


def compute_vpd_kpa(temp_c: float, dewpoint_c: float) -> float:
    """Computes Vapor Pressure Deficit (kPa) using Magnus-Tetens saturation vapor pressure."""
    es = 0.61078 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = 0.61078 * np.exp((17.27 * dewpoint_c) / (dewpoint_c + 237.3))
    return float(max(0.0, es - ea))


def extract_sample_features(lon: float, lat: float, event_date_str: str, label: int) -> dict | None:
    """
    Extracts strictly pre-fire Sentinel-2 indices, ERA5-Land weather, and DEM terrain
    for a single coordinate and timestamp.
    """
    point = ee.Geometry.Point([lon, lat])
    event_dt = datetime.strptime(event_date_str, "%Y-%m-%d")

    # Strict temporal lag: [t0 - 35 days, t0 - 5 days] prevents smoke/burn-scar leakage
    s2_end = (event_dt - timedelta(days=5)).strftime("%Y-%m-%d")
    s2_start = (event_dt - timedelta(days=35)).strftime("%Y-%m-%d")

    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(point)
        .filterDate(s2_start, s2_end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
        .map(mask_s2_clouds_scl)
        .map(add_spectral_indices)
    )

    if s2_col.size().getInfo() == 0:
        return None

    s2_median = s2_col.select(["NDVI", "NDMI", "NBR"]).median()

    # 7-day pre-fire weather window from ERA5-Land Daily Aggregated
    wx_end = (event_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    wx_start = (event_dt - timedelta(days=8)).strftime("%Y-%m-%d")

    era5 = (
        ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
        .filterBounds(point)
        .filterDate(wx_start, wx_end)
        .select([
            "temperature_2m_max",
            "dewpoint_temperature_2m",
            "u_component_of_wind_10m",
            "v_component_of_wind_10m",
            "total_precipitation_sum",
        ])
    )
    wx_mean = era5.mean()
    wx_max = era5.max()

    # Restore native projection before computing slope/aspect so neighborhood gradients resolve
    dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    dem_proj = dem_col.first().projection()
    dem = dem_col.mosaic().setDefaultProjection(dem_proj)
    terrain = ee.Terrain.products(dem).select(["DEM", "slope", "aspect"])

    # Stack all features into a single multi-band image and sample at 30m scale
    feature_stack = (
        s2_median
        .addBands(terrain)
        .addBands(wx_max.select(["temperature_2m_max"]).rename("temp_max_k"))
        .addBands(wx_mean.select(["dewpoint_temperature_2m"]).rename("dewpoint_k"))
        .addBands(wx_mean.select(["u_component_of_wind_10m", "v_component_of_wind_10m"]))
        .addBands(wx_mean.select(["total_precipitation_sum"]).rename("precip_mean_m"))
    )

    sample = feature_stack.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=point.buffer(150),  # 300m diameter footprint matching VIIRS 375m pixel
        scale=30,
        maxPixels=1e6,
    ).getInfo()

    required_keys = ["NDVI", "NDMI", "NBR", "DEM", "slope", "aspect", "temp_max_k", "dewpoint_k"]
    if not sample or any(sample.get(k) is None for k in required_keys):
        return None

    # Unit conversions & physical derived variables
    temp_c = sample["temp_max_k"] - 273.15
    dew_c = sample["dewpoint_k"] - 273.15
    wind_speed = float(np.hypot(sample["u_component_of_wind_10m"], sample["v_component_of_wind_10m"]))
    vpd_kpa = compute_vpd_kpa(temp_c, dew_c)

    return {
        "lon": lon,
        "lat": lat,
        "date": event_date_str,
        "label": label,
        "NDVI": round(sample["NDVI"], 4),
        "NDMI": round(sample["NDMI"], 4),
        "NBR": round(sample["NBR"], 4),
        "elevation_m": round(sample["DEM"], 1),
        "slope_deg": round(sample["slope"], 2),
        "aspect_deg": round(sample["aspect"], 1),
        "temp_max_c": round(temp_c, 2),
        "vpd_kpa": round(vpd_kpa, 3),
        "wind_speed_ms": round(wind_speed, 2),
        "precip_7d_mm": round(sample["precip_mean_m"] * 1000.0, 2),
    }


def fetch_firms_hotspots_gee(start_date: str, end_date: str, limit: int = 50) -> list[dict]:
    """Pulls active fire detections inside Iberia from GEE FIRMS collection."""
    firms = (
        ee.ImageCollection("FIRMS")
        .filterBounds(IBERIA_ROI)
        .filterDate(start_date, end_date)
    )

    def extract_points(img):
        # T21 brightness temperature > 330K filters out low-confidence thermal noise
        hotspots = img.select("T21").gt(330).selfMask()
        vectors = hotspots.reduceToVectors(
            geometry=IBERIA_ROI,
            scale=1000,
            geometryType="centroid",
            maxPixels=1e8,
        )
        date_str = img.date().format("YYYY-MM-dd")
        return vectors.map(lambda f: f.set("date", date_str))

    fc = firms.map(extract_points).flatten().limit(limit)
    features = fc.getInfo()["features"]

    events = []
    for feat in features:
        coords = feat["geometry"]["coordinates"]
        events.append({
            "lon": coords[0],
            "lat": coords[1],
            "date": feat["properties"]["date"],
        })
    return events


if __name__ == "__main__":
    print("Querying sample historical fire hotspots in Iberia (Summer 2025)...")
    positives = fetch_firms_hotspots_gee("2025-07-15", "2025-08-25", limit=15)
    print(f"Retrieved {len(positives)} fire events. Extracting pre-fire features...")

    rows = []
    for ev in positives:
        row = extract_sample_features(ev["lon"], ev["lat"], ev["date"], label=1)
        if row:
            rows.append(row)
            print(
                f"[FIRE]    {row['date']} ({row['lat']:.2f}, {row['lon']:.2f}) -> "
                f"NDMI: {row['NDMI']}, VPD: {row['vpd_kpa']} kPa, Slope: {row['slope_deg']} deg"
            )

    df = pd.DataFrame(rows)
    df.to_csv("iberia_wildfire_sample.csv", index=False)
    print(f"\nSaved {len(df)} feature rows to iberia_wildfire_sample.csv")