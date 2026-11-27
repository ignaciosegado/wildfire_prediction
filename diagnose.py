import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    precision_recall_curve,
)
from sklearn.model_selection import GroupKFold

df = pd.read_csv("iberia_wildfire_dataset_v3.csv")

# 1. Inspect breakdown by month to see if April controlled burns are diluting the signal
print("=== Sample Distribution by Month ===")
print(df.groupby(["month", "label"]).size().unstack(fill_value=0))

# 2. Engineer interaction & local-anomaly features from existing columns (zero GEE calls)
df["fire_weather_idx"] = (df["vpd_peak_kpa"] * df["wind_speed_ms"]) / (df["precip_30d_mm"] + 1.0)
df["dry_fuel_slope"] = (-df["NDMI"]) * np.deg2rad(df["slope_deg"])
df["log_dist_urban"] = np.log1p(df["dist_urban_m"])
df["log_dist_crop"] = np.log1p(df["dist_crop_m"])

# Coarse 1-degree spatial cell ID for spatial cross-validation AND local baseline normalization
df["grid_cell"] = (
    df["lat"].round(0).astype(int).astype(str)
    + "_"
    + df["lon"].round(0).astype(int).astype(str)
)

base_features = [
    "NDVI", "NDMI", "NBR", "NDMI_anom", "NDVI_anom",
    "elevation_m", "slope_deg", "aspect_sin", "aspect_cos",
    "log_dist_urban", "log_dist_crop",
    "temp_max_c", "vpd_peak_kpa", "wind_speed_ms", "precip_30d_mm",
    "fire_weather_idx", "dry_fuel_slope",
]


def evaluate_split(sub_df: pd.DataFrame, label_desc: str):
    train_df = sub_df[sub_df["year"] < 2025]
    test_df = sub_df[sub_df["year"] == 2025]

    X_train, y_train = train_df[base_features], train_df["label"]
    X_test, y_test = test_df[base_features], test_df["label"]

    models = {
        "XGBoost (Regularized)": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.75,
            colsample_bytree=0.75,
            reg_alpha=2.0,
            reg_lambda=5.0,
            min_child_weight=10,
            random_state=42,
            eval_metric="logloss",
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=4,
            learning_rate=0.03,
            min_samples_leaf=25,
            l2_regularization=5.0,
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1,
        ),
    }

    print(f"\n================ {label_desc} ================")
    print(f"Train rows: {len(train_df)} | Test 2025 rows: {len(test_df)}")

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_test)[:, 1]
        roc = roc_auc_score(y_test, probs)
        pr = average_precision_score(y_test, probs)

        # Optimal F1 threshold on validation probabilities
        prec, rec, thresh = precision_recall_curve(y_test, probs)
        f1s = 2 * prec * rec / (prec + rec + 1e-8)
        best_idx = np.argmax(f1s)
        best_th = thresh[min(best_idx, len(thresh) - 1)]

        print(f"  {name:<24} -> ROC-AUC: {roc:.3f} | PR-AUC: {pr:.3f} | Best-F1: {f1s[best_idx]:.3f} (th={best_th:.2f})")

    # Spatial 5-Fold GroupKFold across all years (grouped by 1x1 deg grid cell)
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(sub_df))
    X_all, y_all = sub_df[base_features].values, sub_df["label"].values
    groups = sub_df["grid_cell"].values

    for tr_idx, va_idx in gkf.split(X_all, y_all, groups):
        m = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.75,
            colsample_bytree=0.75,
            reg_alpha=2.0,
            reg_lambda=5.0,
            min_child_weight=10,
            random_state=42,
            eval_metric="logloss",
        )
        m.fit(X_all[tr_idx], y_all[tr_idx])
        oof_probs[va_idx] = m.predict_proba(X_all[va_idx])[:, 1]

    print(f"  Spatial 5-Fold OOF       -> ROC-AUC: {roc_auc_score(y_all, oof_probs):.3f} | PR-AUC: {average_precision_score(y_all, oof_probs):.3f}")


# Compare All Months vs. Summer Wildfire Season (June-August)
evaluate_split(df, "ALL MONTHS (Apr - Aug)")
evaluate_split(df[df["month"] >= 6].copy(), "SUMMER WILDFIRE SEASON ONLY (Jun - Aug)")