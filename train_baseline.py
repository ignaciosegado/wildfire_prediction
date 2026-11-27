import ee
import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
import xgboost as xgb

EE_PROJECT = "primeval-stack-337111"
ee.Initialize(project=EE_PROJECT)

IBERIA_ROI = ee.Geometry.Rectangle([-9.6, 35.9, 3.4, 43.8])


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


def build_static_layers() -> tuple[ee.Image, ee.Image]:
    """Builds 30m terrain derivatives and WUI/agricultural ignition-proximity layers."""
    dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    dem_proj = dem_col.first().projection()
    dem = dem_col.mosaic().setDefaultProjection(dem_proj)
    terrain = ee.Terrain.products(dem).select(["DEM", "slope", "aspect"])

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    # Vegetated fuel mask: 10 = Tree cover, 20 = Shrubland, 30 = Grassland
    veg_mask = wc.eq(10).Or(wc.eq(20)).Or(wc.eq(30)).selfMask()

    # Euclidean distance (in meters) to Built-up (50) and Cropland (40) ignition interfaces
    urban_dist = (
        wc.eq(50)
        .fastDistanceTransform(neighborhood=512, units="pixels", metric="squared_euclidean")
        .sqrt()
        .multiply(10.0)  # WorldCover native scale is 10m
        .rename("dist_urban_m")
    )
    crop_dist = (
        wc.eq(40)
        .fastDistanceTransform(neighborhood=512, units="pixels", metric="squared_euclidean")
        .sqrt()
        .multiply(10.0)
        .rename("dist_crop_m")
    )

    static_stack = terrain.addBands([urban_dist, crop_dist])
    return static_stack, veg_mask


def generate_window_samples(
    start_date: str,
    end_date: str,
    n_pos: int,
    n_neg: int,
    static_stack: ee.Image,
    veg_mask: ee.Image,
    seed: int = 42,
) -> pd.DataFrame:
    window_start_dt = datetime.strptime(start_date, "%Y-%m-%d")

    # 1. Vegetation-masked active fire hotspots
    firms = (
        ee.ImageCollection("FIRMS")
        .filterBounds(IBERIA_ROI)
        .filterDate(start_date, end_date)
    )
    fire_raw = firms.select("T21").max().gt(335)
    fire_veg = fire_raw.And(veg_mask.unmask(0)).selfMask().rename("fire")

    pos_fc = fire_veg.stratifiedSample(
        numPoints=n_pos,
        classBand="fire",
        region=IBERIA_ROI,
        scale=1000,
        seed=seed,
        geometries=True,
    ).map(lambda f: f.set("label", 1))

    # 2. Vegetated pseudo-absences >= 15 km from active fires
    fire_buffer = fire_raw.unmask(0).focal_max(radius=15000, units="meters").eq(0)
    neg_zone = veg_mask.updateMask(fire_buffer).rename("veg")

    neg_fc = neg_zone.stratifiedSample(
        numPoints=n_neg,
        classBand="veg",
        region=IBERIA_ROI,
        scale=1000,
        seed=seed + 1,
        geometries=True,
    ).map(lambda f: f.set("label", 0))

    all_points = pos_fc.merge(neg_fc)

    # 3. Strictly lagged pre-fire Sentinel-2 indices & 1-year seasonal anomaly
    s2_end = (window_start_dt - timedelta(days=2)).strftime("%Y-%m-%d")
    s2_start = (window_start_dt - timedelta(days=32)).strftime("%Y-%m-%d")
    base_end = (window_start_dt - timedelta(days=367)).strftime("%Y-%m-%d")
    base_start = (window_start_dt - timedelta(days=397)).strftime("%Y-%m-%d")

    s2_recent = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(IBERIA_ROI)
        .filterDate(s2_start, s2_end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
        .map(mask_s2_clouds_scl)
        .map(add_spectral_indices)
        .select(["NDVI", "NDMI", "NBR"])
        .median()
    )

    s2_prev = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(IBERIA_ROI)
        .filterDate(base_start, base_end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
        .map(mask_s2_clouds_scl)
        .map(add_spectral_indices)
        .select(["NDVI", "NDMI"])
        .median()
    )

    ndmi_anom = s2_recent.select("NDMI").subtract(s2_prev.select("NDMI")).rename("NDMI_anom")
    ndvi_anom = s2_recent.select("NDVI").subtract(s2_prev.select("NDVI")).rename("NDVI_anom")

    # 4A. Acute fire weather (tight 5-day window around ignition period)
    acute_start = (window_start_dt - timedelta(days=2)).strftime("%Y-%m-%d")
    acute_end = (window_start_dt + timedelta(days=4)).strftime("%Y-%m-%d")
    era5_acute = (
        ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
        .filterBounds(IBERIA_ROI)
        .filterDate(acute_start, acute_end)
        .select([
            "temperature_2m_max",
            "dewpoint_temperature_2m",
            "u_component_of_wind_10m",
            "v_component_of_wind_10m",
        ])
    )
    wx_max = era5_acute.max()
    wx_min_dew = era5_acute.min().select(["dewpoint_temperature_2m"]).rename("dewpoint_min_k")
    wx_mean_wind = era5_acute.mean().select(["u_component_of_wind_10m", "v_component_of_wind_10m"])

    # 4B. 30-day antecedent precipitation deficit
    drought_start = (window_start_dt - timedelta(days=30)).strftime("%Y-%m-%d")
    precip_30d = (
        ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
        .filterBounds(IBERIA_ROI)
        .filterDate(drought_start, window_start_dt.strftime("%Y-%m-%d"))
        .select("total_precipitation_sum")
        .sum()
        .rename("precip_30d_m")
    )

    feature_stack = (
        s2_recent
        .addBands([ndmi_anom, ndvi_anom])
        .addBands(static_stack)
        .addBands(wx_max.select(["temperature_2m_max"]).rename("temp_max_k"))
        .addBands(wx_min_dew)
        .addBands(wx_mean_wind)
        .addBands(precip_30d)
    )

    sampled = feature_stack.reduceRegions(
        collection=all_points,
        reducer=ee.Reducer.mean(),
        scale=30,
    ).getInfo()

    rows = []
    required = [
        "NDVI", "NDMI", "NBR", "NDMI_anom", "NDVI_anom",
        "DEM", "slope", "aspect", "dist_urban_m", "dist_crop_m",
        "temp_max_k", "dewpoint_min_k", "precip_30d_m",
    ]
    for feat in sampled["features"]:
        props = feat["properties"]
        coords = feat["geometry"]["coordinates"]
        if any(props.get(k) is None for k in required):
            continue

        temp_c = props["temp_max_k"] - 273.15
        dew_c = props["dewpoint_min_k"] - 273.15
        es = 0.61078 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
        ea = 0.61078 * np.exp((17.27 * dew_c) / (dew_c + 237.3))
        vpd_peak_kpa = float(max(0.0, es - ea))
        wind_ms = float(np.hypot(props["u_component_of_wind_10m"], props["v_component_of_wind_10m"]))
        aspect_rad = np.deg2rad(props["aspect"])

        rows.append({
            "lon": coords[0],
            "lat": coords[1],
            "year": window_start_dt.year,
            "month": window_start_dt.month,
            "window_start": start_date,
            "label": int(props["label"]),
            "NDVI": props["NDVI"],
            "NDMI": props["NDMI"],
            "NBR": props["NBR"],
            "NDMI_anom": props["NDMI_anom"],
            "NDVI_anom": props["NDVI_anom"],
            "elevation_m": props["DEM"],
            "slope_deg": props["slope"],
            "aspect_sin": float(np.sin(aspect_rad)),
            "aspect_cos": float(np.cos(aspect_rad)),
            "dist_urban_m": props["dist_urban_m"],
            "dist_crop_m": props["dist_crop_m"],
            "temp_max_c": temp_c,
            "vpd_peak_kpa": vpd_peak_kpa,
            "wind_speed_ms": wind_ms,
            "precip_30d_mm": props["precip_30d_m"] * 1000.0,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    static_stack, veg_mask = build_static_layers()

    # 24 multi-season windows across 2019-2025 (~4,000 target samples)
    windows = []
    seed_counter = 100
    for yr in range(2019, 2026):
        seasonal_dates = [
            (f"{yr}-04-15", f"{yr}-04-30", 50, 50),
            (f"{yr}-06-15", f"{yr}-06-30", 75, 75),
            (f"{yr}-07-20", f"{yr}-08-04", 100, 100),
            (f"{yr}-08-10", f"{yr}-08-25", 100, 100),
        ]
        for s_d, e_d, np_cnt, nn_cnt in seasonal_dates:
            windows.append((s_d, e_d, np_cnt, nn_cnt, seed_counter))
            seed_counter += 10

    dfs = []
    for start_d, end_d, n_p, n_n, seed in windows:
        print(f"Extracting {start_d} -> {end_d}...")
        try:
            df_w = generate_window_samples(start_d, end_d, n_p, n_n, static_stack, veg_mask, seed=seed)
            print(f"  Retrieved {len(df_w)} valid rows (Pos: {df_w['label'].sum()}, Neg: {(1 - df_w['label']).sum()})")
            dfs.append(df_w)
        except Exception as exc:
            print(f"  Skipped window {start_d} due to GEE transient error: {exc}")
        time.sleep(1.0)

    df = pd.concat(dfs, ignore_index=True)
    df.to_csv("iberia_wildfire_dataset_v3.csv", index=False)
    print(f"\nTotal dataset saved: {len(df)} rows -> iberia_wildfire_dataset_v3.csv")

    feature_cols = [
        "NDVI", "NDMI", "NBR", "NDMI_anom", "NDVI_anom",
        "elevation_m", "slope_deg", "aspect_sin", "aspect_cos",
        "dist_urban_m", "dist_crop_m",
        "temp_max_c", "vpd_peak_kpa", "wind_speed_ms", "precip_30d_mm",
    ]

    train_df = df[df["year"] < 2025]
    test_df = df[df["year"] == 2025]

    X_train, y_train = train_df[feature_cols], train_df["label"]
    X_test, y_test = test_df[feature_cols], test_df["label"]

    print(f"\nTemporal Split -> Train (2019-2024): {len(train_df)} rows | Unseen 2025 Test: {len(test_df)} rows")

    model = xgb.XGBClassifier(
        n_estimators=350,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    print(f"\nUnseen 2025 Test ROC-AUC: {roc_auc_score(y_test, probs):.3f}")
    print(f"Unseen 2025 Test PR-AUC:  {average_precision_score(y_test, probs):.3f}")
    print("\nClassification Report (Unseen 2025):")
    print(classification_report(y_test, preds, target_names=["No Fire (Veg)", "Active Fire"]))

    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("Feature Importances (Gain):")
    for feat_name, score in importances.items():
        print(f"  {feat_name:<16} {score:.4f}")

    # Re-fit on full 2019-2025 dataset and save production baseline weights
    model.fit(df[feature_cols], df["label"])
    model.save_model("iberia_xgb_wildfire_v3.json")
    print("\nSaved full-dataset model -> iberia_xgb_wildfire_v3.json")