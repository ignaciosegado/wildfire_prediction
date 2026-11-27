import ee
import urllib.request
import numpy as np
import rasterio
import xgboost as xgb
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

EE_PROJECT = "primeval-stack-337111"
ee.Initialize(project=EE_PROJECT)

# Target Case Study: Ourense / Zamora / Northern Portugal border
TARGET_ROI = ee.Geometry.Rectangle([-7.35, 41.75, -6.75, 42.20])
TARGET_DATE = "2025-08-10"

# Exact band order stacked in export_feature_raster()
BAND_NAMES = [
    "NDVI",                      # 0
    "NDMI",                      # 1
    "NBR",                       # 2
    "NDMI_anom",                 # 3
    "NDVI_anom",                 # 4
    "DEM",                       # 5
    "slope",                     # 6
    "aspect",                    # 7
    "temp_max_k",                # 8
    "dewpoint_k",                # 9
    "u_component_of_wind_10m",   # 10
    "v_component_of_wind_10m",   # 11
    "precip_sum_m",              # 12
    "veg_mask",                  # 13
    "actual_fire",               # 14
]


def mask_s2_clouds_scl(image: ee.Image) -> ee.Image:
    scl = image.select("SCL")
    clear_mask = (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    return image.updateMask(clear_mask).divide(10000.0)


def add_spectral_indices(image: ee.Image) -> ee.Image:
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndmi = image.normalizedDifference(["B8", "B11"]).rename("NDMI")
    nbr = image.normalizedDifference(["B8", "B12"]).rename("NBR")
    return image.addBands([ndvi, ndmi, nbr])


def export_feature_raster(roi: ee.Geometry, target_date_str: str, out_tif: str = "ourense_features.tif"):
    """Downloads an aligned multi-band predictor GeoTIFF for spatial inference."""
    dt = datetime.strptime(target_date_str, "%Y-%m-%d")

    s2_end = (dt - timedelta(days=2)).strftime("%Y-%m-%d")
    s2_start = (dt - timedelta(days=32)).strftime("%Y-%m-%d")
    base_end = (dt - timedelta(days=367)).strftime("%Y-%m-%d")
    base_start = (dt - timedelta(days=397)).strftime("%Y-%m-%d")

    s2_recent = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(s2_start, s2_end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
        .map(mask_s2_clouds_scl)
        .map(add_spectral_indices)
        .select(["NDVI", "NDMI", "NBR"])
        .median()
    )

    s2_prev = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(base_start, base_end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
        .map(mask_s2_clouds_scl)
        .map(add_spectral_indices)
        .select(["NDVI", "NDMI"])
        .median()
    )

    ndmi_anom = s2_recent.select("NDMI").subtract(s2_prev.select("NDMI")).rename("NDMI_anom")
    ndvi_anom = s2_recent.select("NDVI").subtract(s2_prev.select("NDVI")).rename("NDVI_anom")

    dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    dem_proj = dem_col.first().projection()
    dem = dem_col.mosaic().setDefaultProjection(dem_proj)
    terrain = ee.Terrain.products(dem).select(["DEM", "slope", "aspect"])

    wx_start = (dt - timedelta(days=10)).strftime("%Y-%m-%d")
    wx_end = (dt + timedelta(days=5)).strftime("%Y-%m-%d")
    era5 = (
        ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
        .filterBounds(roi)
        .filterDate(wx_start, wx_end)
        .select([
            "temperature_2m_max",
            "dewpoint_temperature_2m",
            "u_component_of_wind_10m",
            "v_component_of_wind_10m",
            "total_precipitation_sum",
        ])
    )
    wx_max = era5.max()
    wx_mean = era5.mean()
    wx_sum = era5.sum()

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    veg_mask = wc.eq(10).Or(wc.eq(20)).Or(wc.eq(30)).rename("veg_mask")

    firms_end = (dt + timedelta(days=10)).strftime("%Y-%m-%d")
    firms_truth = (
        ee.ImageCollection("FIRMS")
        .filterBounds(roi)
        .filterDate(target_date_str, firms_end)
        .select("T21")
        .max()
        .gt(335)
        .unmask(0)
        .rename("actual_fire")
    )

    stack = (
        s2_recent
        .addBands(ndmi_anom)
        .addBands(ndvi_anom)
        .addBands(terrain)
        .addBands(wx_max.select(["temperature_2m_max"]).rename("temp_max_k"))
        .addBands(wx_mean.select(["dewpoint_temperature_2m"]).rename("dewpoint_k"))
        .addBands(wx_mean.select(["u_component_of_wind_10m", "v_component_of_wind_10m"]))
        .addBands(wx_sum.select(["total_precipitation_sum"]).rename("precip_sum_m"))
        .addBands(veg_mask)
        .addBands(firms_truth)
        .toFloat()
    )

    print("Requesting 100m aligned predictor raster from Earth Engine...")
    url = stack.getDownloadURL({
        "region": roi,
        "scale": 100,
        "crs": "EPSG:25830",
        "format": "GEO_TIFF",
    })

    urllib.request.urlretrieve(url, out_tif)
    print(f"Downloaded multi-band GeoTIFF -> {out_tif}")


def run_spatial_inference(tif_path: str, model_path: str, out_png: str = "wildfire_risk_map.png"):
    model = xgb.XGBClassifier()
    model.load_model(model_path)

    with rasterio.open(tif_path) as src:
        data = src.read()  # Shape: (15, H, W)
        profile = src.profile

    b_idx = {name: i for i, name in enumerate(BAND_NAMES)}
    _, H, W = data.shape

    temp_c = data[b_idx["temp_max_k"]] - 273.15
    dew_c = data[b_idx["dewpoint_k"]] - 273.15
    es = 0.61078 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = 0.61078 * np.exp((17.27 * dew_c) / (dew_c + 237.3))
    vpd_kpa = np.maximum(0.0, es - ea)
    wind_ms = np.hypot(data[b_idx["u_component_of_wind_10m"]], data[b_idx["v_component_of_wind_10m"]])
    precip_mm = data[b_idx["precip_sum_m"]] * 1000.0

    feature_stack = np.stack([
        data[b_idx["NDVI"]],
        data[b_idx["NDMI"]],
        data[b_idx["NBR"]],
        data[b_idx["NDMI_anom"]],
        data[b_idx["NDVI_anom"]],
        data[b_idx["DEM"]],
        data[b_idx["slope"]],
        data[b_idx["aspect"]],
        temp_c,
        vpd_kpa,
        wind_ms,
        precip_mm,
    ], axis=-1)

    flat_X = feature_stack.reshape(-1, 12)
    valid_mask = np.isfinite(flat_X).all(axis=1) & (data[b_idx["veg_mask"]].reshape(-1) == 1)

    risk_flat = np.full(flat_X.shape[0], np.nan, dtype=np.float32)
    risk_flat[valid_mask] = model.predict_proba(flat_X[valid_mask])[:, 1]
    risk_map = risk_flat.reshape(H, W)

    out_profile = profile.copy()
    out_profile.update(count=1, dtype="float32", nodata=np.nan)
    with rasterio.open("predicted_risk_100m.tif", "w", **out_profile) as dst:
        dst.write(risk_map, 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)

    im0 = axes[0].imshow(data[b_idx["NDMI"]], cmap="RdYlBu", vmin=-0.2, vmax=0.5)
    axes[0].set_title(f"Pre-Fire Canopy Moisture (NDMI)\nBefore {TARGET_DATE}")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(risk_map, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[1].set_title("Predicted Wildfire Risk (XGBoost)\nVegetated Fuel Only")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    axes[2].imshow(risk_map, cmap="Greys", alpha=0.45, vmin=0.0, vmax=1.0)
    fire_overlay = np.ma.masked_where(data[b_idx["actual_fire"]] == 0, data[b_idx["actual_fire"]])
    axes[2].imshow(fire_overlay, cmap="autumn", vmin=0, vmax=1)
    axes[2].set_title("Actual FIRMS Hotspots\n(Next 10 Days)")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(out_png)
    print(f"Saved risk visualization -> {out_png} and GeoTIFF -> predicted_risk_100m.tif")


if __name__ == "__main__":
    # export_feature_raster(TARGET_ROI, TARGET_DATE, out_tif="ourense_features.tif")  # Already downloaded
    run_spatial_inference("ourense_features.tif", "iberia_xgb_wildfire.json")