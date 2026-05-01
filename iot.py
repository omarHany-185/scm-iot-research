"""
IoT-Based Supply Chain Monitoring with Machine Learning for Backorder Prediction.
Run: python iot.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.ensemble import IsolationForest
import xgboost as xgb
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from matplotlib.patches import Patch

# ───────────────────────────────────────────────────────────────────────────────
# PART 1 — IoT ANALYSIS
# ───────────────────────────────────────────────────────────────────────────────

def part1_iot_analysis():
    print("=" * 70)
    print("PART 1 — IoT ANALYSIS")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # 1. Load and clean
    # -------------------------------------------------------------------------
    df = pd.read_csv("bdt_mba_supplychain_dataset_2024.csv")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="%Y-%m-%d %H:%M:%S")
    df["Last_Maintenance"] = pd.to_datetime(df["Last_Maintenance"], format="%Y-%m-%d", errors="coerce")
    df = df.sort_values("Timestamp").reset_index(drop=True)
    print(f"[1] Loaded {len(df)} IoT records  |  {df.shape[1]} columns")
    print(f"    Timestamp range: {df['Timestamp'].min()} → {df['Timestamp'].max()}")

    # -------------------------------------------------------------------------
    # 2. EDA & Visualizations
    # -------------------------------------------------------------------------
    print("\n[2] Generating EDA visualizations …")

    # ── 2a Rolling average time series ───────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    window = 10
    for ax, col, label in zip(
        axes,
        ["Temperature", "Vibration"],
        ["Temperature (°C)", "Vibration (mm/s)"],
    ):
        raw = df[col].values
        rol = pd.Series(raw).rolling(window, min_periods=1).mean().values
        ax.plot(df["Timestamp"], raw, alpha=0.3, label="Raw")
        ax.plot(df["Timestamp"], rol, color="darkblue", linewidth=2, label=f"Rolling mean (w={window})")
        ax.set_ylabel(label)
        ax.set_title(f"{label} Over Time")
        ax.legend()
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.show()

    # ── 2b Temperature distribution by efficiency label ─────────────────────
    label_names = {0: "Low", 1: "Medium", 2: "High"}
    fig, ax = plt.subplots(figsize=(8, 5))
    for val, name in label_names.items():
        subset = df[df["SupplyChain_Efficiency_Label"] == val]["Temperature"]
        ax.hist(subset, bins=20, alpha=0.6, label=f"Class {val} ({name})")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Frequency")
    ax.set_title("Temperature Distribution by Supply Chain Efficiency Class")
    ax.legend()
    plt.tight_layout()
    plt.show()
    print("    ✓ 02_temperature_by_class.png")

    # ── 2c Average Logistics_Cost by efficiency class ───────────────────────
    cost_means = df.groupby("SupplyChain_Efficiency_Label")["Logistics_Cost"].mean()
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        [label_names[i] for i in cost_means.index],
        cost_means.values,
        color=["#d62728", "#ff7f0e", "#2ca02c"],
    )
    for bar, val in zip(bars, cost_means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"${val:.1f}", ha="center", fontsize=10)
    ax.set_xlabel("Efficiency Class")
    ax.set_ylabel("Average Logistics Cost ($)")
    ax.set_title("Average Logistics Cost by Efficiency Class")
    plt.tight_layout()
    plt.show()
    print("    ✓ 03_logistics_cost_by_class.png")

    # ── 2d Hexbin: Resource_Utilization vs Delivery_Efficiency ────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    hb = ax.hexbin(df["Resource_Utilization"], df["Delivery_Efficiency"],
                   gridsize=20, cmap="YlOrRd", mincnt=1)
    plt.colorbar(hb, ax=ax, label="Count")
    ax.set_xlabel("Resource Utilization")
    ax.set_ylabel("Delivery Efficiency")
    ax.set_title("Density: Resource Utilization vs Delivery Efficiency")
    plt.tight_layout()
    plt.show()
    print("    ✓ 04_resource_vs_delivery_hexbin.png")

    # ── 2e Correlation heatmap ───────────────────────────────────────────────
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation Heatmap — IoT Numeric Features")
    plt.tight_layout()
    plt.show()
    print("    ✓ 05_correlation_heatmap.png")

    # ── 2f Downtime_Hours vs Condition_Score ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # hexbin
    hb = axes[0].hexbin(df["Condition_Score"], df["Downtime_Hours"],
                         gridsize=20, cmap="Blues", mincnt=1)
    plt.colorbar(hb, ax=axes[0], label="Count")
    axes[0].set_xlabel("Condition Score")
    axes[0].set_ylabel("Downtime Hours")
    axes[0].set_title("Downtime vs Condition Score (Density)")

    # boxplot by efficiency class
    df["Class_Name"] = df["SupplyChain_Efficiency_Label"].map(label_names)
    sns.boxplot(data=df, x="Class_Name", y="Downtime_Hours",
                order=["Low", "Medium", "High"], ax=axes[1],
                palette=["#d62728", "#ff7f0e", "#2ca02c"])
    axes[1].set_xlabel("Efficiency Class")
    axes[1].set_ylabel("Downtime Hours")
    axes[1].set_title("Downtime Hours by Efficiency Class")

    plt.tight_layout()
    plt.show()
    print("    ✓ 06_downtime_condition_boxplot.png")

    # -------------------------------------------------------------------------
    # 3. Risk labeling
    # -------------------------------------------------------------------------
    print("\n[3] Risk labeling …")
    p75 = df["Downtime_Hours"].quantile(0.75)
    df["Risk"] = (df["Downtime_Hours"] > p75).astype(int)
    n_risky = df["Risk"].sum()
    pct_risky = 100 * n_risky / len(df)
    print(f"    Threshold (75th percentile Downtime_Hours): {p75:.2f} h")
    print(f"    Risky shipments: {n_risky} ({pct_risky:.1f}%)")

    # -------------------------------------------------------------------------
    # 4. ML Risk Model
    # -------------------------------------------------------------------------
    print("\n[4] Training ML risk models …")
    # NOTE: Downtime_Hours is EXCLUDED — it is the basis of the Risk label itself
    # (Risk = Downtime_Hours > 75th percentile). Including it = direct leakage.
    feature_cols = ["Temperature", "Vibration", "Condition_Score",
                    "Resource_Utilization", "Delivery_Efficiency",
                    "Logistics_Cost"]
    X = df[feature_cols]
    y = df["Risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    results = {}

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    results["Random Forest"] = {
        "accuracy": accuracy_score(y_test, rf_pred),
        "precision": precision_score(y_test, rf_pred),
        "recall": recall_score(y_test, rf_pred),
        "f1": f1_score(y_test, rf_pred),
        "confusion": confusion_matrix(y_test, rf_pred),
        "feature_importances": dict(zip(feature_cols, rf.feature_importances_)),
    }

    # XGBoost
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    spw = n_neg / n_pos
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, scale_pos_weight=spw, n_jobs=-1,
        eval_metric="logloss", random_state=42, verbosity=0)
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    results["XGBoost"] = {
        "accuracy": accuracy_score(y_test, xgb_pred),
        "precision": precision_score(y_test, xgb_pred),
        "recall": recall_score(y_test, xgb_pred),
        "f1": f1_score(y_test, xgb_pred),
        "confusion": confusion_matrix(y_test, xgb_pred),
        "feature_importances": dict(zip(feature_cols, xgb_model.feature_importances_)),
    }

    for name, res in results.items():
        print(f"\n    ── {name} ──")
        print(f"    Accuracy:  {res['accuracy']:.4f}")
        print(f"    Precision: {res['precision']:.4f}")
        print(f"    Recall:    {res['recall']:.4f}")
        print(f"    F1:        {res['f1']:.4f}")
        print(f"    Confusion Matrix:\n{res['confusion']}")
        fi = sorted(res["feature_importances"].items(), key=lambda x: x[1], reverse=True)
        print("    Feature Importances (ranked):")
        for feat, imp in fi:
            print(f"      {feat:30s} {imp:.4f}")

    # Save model comparison bar chart
    metric_names = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(metric_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (name, res) in enumerate(results.items()):
        vals = [res[m] for m in metric_names]
        ax.bar(x + i * width - width / 2, vals, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in metric_names])
    ax.set_ylabel("Score")
    ax.set_title("IoT Risk Model — Metric Comparison")
    ax.legend()
    ax.set_ylim(0, 1.1)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    plt.tight_layout()
    plt.show()
    print("\n    ✓ 07_model_comparison.png")

    # -------------------------------------------------------------------------
    # 5. Anomaly Detection
    # -------------------------------------------------------------------------
    print("\n[5] Anomaly detection …")
    iso = IsolationForest(contamination=0.1, random_state=42, n_jobs=-1)
    df["Anomaly"] = iso.fit_predict(df[feature_cols])
    df["Anomaly_Label"] = df["Anomaly"].map({1: "Normal", -1: "Anomaly"})
    anomaly_df = df[df["Anomaly"] == -1]
    normal_df = df[df["Anomaly"] == 1]
    print(f"    Anomalies detected: {len(anomaly_df)} ({100*len(anomaly_df)/len(df):.1f}%)")
    compare_cols = ["Temperature", "Vibration", "Downtime_Hours"]
    print("    Comparison — anomalous vs normal records:")
    for col in compare_cols:
        a_mean = anomaly_df[col].mean()
        n_mean = normal_df[col].mean()
        print(f"      {col:20s}  Anomaly={a_mean:8.2f}  Normal={n_mean:8.2f}")

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = df["Anomaly"].map({1: "#1f77b4", -1: "#d62728"})
    ax.scatter(df["Temperature"], df["Vibration"], c=colors, alpha=0.7, s=30)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Vibration (mm/s)")
    ax.set_title("Anomaly Detection — Temperature vs Vibration")
    ax.legend(handles=[Patch(color="#1f77b4", label="Normal"),
                       Patch(color="#d62728", label="Anomaly")])
    plt.tight_layout()
    plt.show()
    print("    ✓ 08_anomaly_scatter.png")

    # -------------------------------------------------------------------------
    # 6. Time-Series Forecasting — ARIMA(5,1,0)
    # -------------------------------------------------------------------------
    print("\n[6] ARIMA time-series forecasting …")
    forecast_steps = 24

    for col, unit in [("Temperature", "°C"), ("Vibration", "mm/s")]:
        series = df[col].values
        # ADF stationarity test
        adf_result = adfuller(series, autolag="AIC")
        print(f"    {col} ADF statistic: {adf_result[0]:.4f}  p-value: {adf_result[1]:.4f}  "
              f"stationary: {'Yes' if adf_result[1] < 0.05 else 'No'}")

        # Fit ARIMA
        model = ARIMA(series, order=(5, 1, 0))
        fitted = model.fit()
        forecast = fitted.forecast(steps=forecast_steps)

        # Print forecast stats
        print(f"    {col} forecast (next {forecast_steps} steps):  "
              f"mean={forecast.mean():.2f}{unit}  "
              f"min={forecast.min():.2f}{unit}  max={forecast.max():.2f}{unit}")

        # Risk assessment
        hist_mean = np.mean(series)
        hist_std = np.std(series)
        forecast_max = forecast.max()
        if forecast_max > hist_mean + 2 * hist_std:
            print(f"    {col} risk: HIGH — forecast exceeds 2σ threshold "
                  f"({hist_mean + 2*hist_std:.2f}{unit})")
        elif forecast_max > hist_mean + 1.5 * hist_std:
            print(f"    {col} risk: MODERATE")
        else:
            print(f"    {col} risk: LOW")

        # Plot
        n = len(series)
        hist_range = range(n)
        fc_range = range(n, n + forecast_steps)
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.plot(list(hist_range), series, color="steelblue", label="Observed")
        ax.plot(list(fc_range), forecast, color="crimson", linewidth=2, linestyle="--",
                label="Forecast")
        ax.axhline(hist_mean + 2 * hist_std, color="orange", linestyle=":",
                   label=f"Upper 2σ ({hist_mean + 2*hist_std:.2f}{unit})")
        ax.axhline(hist_mean, color="gray", linestyle="-", alpha=0.5, label=f"Mean ({hist_mean:.2f}{unit})")
        ax.fill_between(list(fc_range), forecast - 1.5, forecast + 1.5,
                       alpha=0.15, color="crimson", label="±1.5 band")
        ax.set_xlabel("Observation Index")
        ax.set_ylabel(f"{col} ({unit})")
        ax.set_title(f"ARIMA(5,1,0) — {col} Forecast ({forecast_steps} Steps Ahead)")
        ax.legend()
        plt.tight_layout()
        plt.show()
        print(f"    ✓ 09_arima_{col.lower()}_forecast.png")

    # -------------------------------------------------------------------------
    # 7. Cost-Benefit Analysis
    # -------------------------------------------------------------------------
    print("\n[7] Cost-Benefit Analysis …")
    cost_by_class = df.groupby("SupplyChain_Efficiency_Label").agg(
        Avg_Logistics_Cost=("Logistics_Cost", "mean"),
        Total_Downtime=("Downtime_Hours", "sum"),
        Avg_Downtime=("Downtime_Hours", "mean"),
        Count=("Risk", "count")
    ).round(2)
    cost_by_class.index = cost_by_class.index.map(label_names)
    print("    " + "-" * 60)
    print(f"    {'Class':<10} {'Avg Cost ($)':<15} {'Avg Downtime (h)':<18} {'Total Downtime (h)':<18}")
    print("    " + "-" * 60)
    for cls in ["Low", "Medium", "High"]:
        row = cost_by_class.loc[cls]
        print(f"    {cls:<10} {row['Avg_Logistics_Cost']:<15.2f} "
              f"{row['Avg_Downtime']:<18.2f} {row['Total_Downtime']:<18.2f}")
    print("    " + "-" * 60)

    # Insurance premium insight
    low_cost = cost_by_class.loc["Low", "Avg_Logistics_Cost"]
    high_cost = cost_by_class.loc["High", "Avg_Logistics_Cost"]
    low_down = cost_by_class.loc["Low", "Avg_Downtime"]
    high_down = cost_by_class.loc["High", "Avg_Downtime"]
    premium = low_cost - high_cost
    downtime_saved = low_down - high_down
    print(f"\n    'Insurance premium' (High→Low class shift): ${premium:.2f}")
    print(f"    Downtime avoided per shipment: {downtime_saved:.2f} hours")
    print(f"    Interpretation: Spending ${premium:.2f} extra per shipment")
    print(f"    avoids {downtime_saved:.2f} hours of downtime on average.")


# ───────────────────────────────────────────────────────────────────────────────
# PART 2 — BACKORDER PREDICTION
# ───────────────────────────────────────────────────────────────────────────────

def part2_backorder_prediction():
    print("\n" + "=" * 70)
    print("PART 2 — BACKORDER PREDICTION")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # Load datasets — kept fully separate, never concatenated
    # -------------------------------------------------------------------------
    print("\n[1] Loading BOP datasets …")
    train_df = pd.read_csv("Training_BOP.csv", low_memory=False)
    test_df = pd.read_csv("Testing_BOP.csv", low_memory=False)
    print(f"    Training: {train_df.shape[0]:,} rows  |  Testing: {test_df.shape[0]:,} rows")

    # Drop sku (ID column, not a predictive feature)
    train_df = train_df.drop(columns=["sku"])
    test_df = test_df.drop(columns=["sku"])

    # Drop rows where target is NaN — BEFORE any encoding
    before_train = len(train_df)
    train_df = train_df.dropna(subset=["went_on_backorder"])
    print(f"    Train rows after NaN target drop: {len(train_df):,} "
          f"(removed {before_train - len(train_df):,})")

    # -------------------------------------------------------------------------
    # Encode categorical columns (Yes/No → 1/0) for both datasets
    # -------------------------------------------------------------------------
    bool_cols = ["deck_risk", "oe_constraint", "ppap_risk", "stop_auto_buy", "rev_stop", "potential_issue"]
    for col in bool_cols:
        train_df[col] = train_df[col].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
        test_df[col] = test_df[col].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    # Encode target — handle both string ("Yes"/"No") and pre-encoded (0/1) values
    # Check actual values, not dtype, since pandas StringDtype != object dtype
    for df_ in (train_df, test_df):
        vals = df_["went_on_backorder"]
        if vals.dtype == object or str(vals.dtype).startswith("string"):
            # String-type column: map Yes/No → 1/0
            df_["went_on_backorder"] = vals.map({"Yes": 1, "No": 0}).fillna(0).astype(int)
        elif set(vals.dropna().unique()).issubset({0, 1, 0.0, 1.0}):
            # Already numeric 0/1: cast directly
            df_["went_on_backorder"] = vals.fillna(0).astype(int)
        else:
            # Mixed or unknown: best-effort map, fill NaN → 0, cast
            df_["went_on_backorder"] = (
                vals.map({"Yes": 1, "No": 0}).fillna(0).astype(int)
            )

    # Fill remaining NaN with column median (train-derived) to avoid leakage
    train_medians = {}
    for col in train_df.columns:
        if train_df[col].isna().any():
            train_medians[col] = train_df[col].median()
            train_df[col] = train_df[col].fillna(train_medians[col])
            test_df[col] = test_df[col].fillna(train_medians[col])
        else:
            train_medians[col] = train_df[col].median()

    # -------------------------------------------------------------------------
    # Train/Val split on training set only
    # -------------------------------------------------------------------------
    X = train_df.drop(columns=["went_on_backorder"])
    y = train_df["went_on_backorder"]

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"\n[2] Train/Val split: {len(X_tr):,} train  |  {len(X_val):,} validation")

    print(f"\n    Class distribution (training subset):")
    print(f"    No backorder:  {(y_tr==0).sum():,} ({(y_tr==0).mean()*100:.2f}%)")
    print(f"    Backorder:     {(y_tr==1).sum():,} ({(y_tr==1).mean()*100:.2f}%)")

    # Scale_pos_weight for imbalanced data
    n_pos = (y_tr == 1).sum()
    n_neg = (y_tr == 0).sum()
    spw = n_neg / n_pos
    print(f"\n    XGBoost scale_pos_weight: {spw:.2f}")

    # -------------------------------------------------------------------------
    # Model training — Random Forest
    # -------------------------------------------------------------------------
    print("\n[3] Training Random Forest …")
    rf = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    rf_val_pred = rf.predict(X_val)

    print(f"\n    Random Forest — Validation Set")
    print(f"    Accuracy:  {accuracy_score(y_val, rf_val_pred):.4f}")
    print(f"    Precision: {precision_score(y_val, rf_val_pred):.4f}")
    print(f"    Recall:   {recall_score(y_val, rf_val_pred):.4f}")
    print(f"    F1:       {f1_score(y_val, rf_val_pred):.4f}")
    print(f"    Confusion Matrix:\n{confusion_matrix(y_val, rf_val_pred)}")
    fi_rf = sorted(
        dict(zip(X.columns, rf.feature_importances_)).items(),
        key=lambda x: x[1], reverse=True)
    print("    Top 10 Feature Importances:")
    for feat, imp in fi_rf[:10]:
        print(f"      {feat:30s} {imp:.4f}")

    # -------------------------------------------------------------------------
    # Model training — XGBoost
    # -------------------------------------------------------------------------
    print("\n[4] Training XGBoost …")
    xgb_model = xgb.XGBClassifier(
        n_estimators=200, scale_pos_weight=spw, n_jobs=-1,
        eval_metric="logloss", random_state=42, verbosity=0)
    xgb_model.fit(X_tr, y_tr)
    xgb_val_pred = xgb_model.predict(X_val)

    print(f"\n    XGBoost — Validation Set")
    print(f"    Accuracy:  {accuracy_score(y_val, xgb_val_pred):.4f}")
    print(f"    Precision: {precision_score(y_val, xgb_val_pred):.4f}")
    print(f"    Recall:   {recall_score(y_val, xgb_val_pred):.4f}")
    print(f"    F1:       {f1_score(y_val, xgb_val_pred):.4f}")
    print(f"    Confusion Matrix:\n{confusion_matrix(y_val, xgb_val_pred)}")
    fi_xgb = sorted(
        dict(zip(X.columns, xgb_model.feature_importances_)).items(),
        key=lambda x: x[1], reverse=True)
    print("    Top 10 Feature Importances:")
    for feat, imp in fi_xgb[:10]:
        print(f"      {feat:30s} {imp:.4f}")

    # -------------------------------------------------------------------------
    # Model comparison bar chart
    # -------------------------------------------------------------------------
    metric_names = ["accuracy", "precision", "recall", "f1"]
    x_pos = np.arange(len(metric_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (name, pred) in enumerate([("Random Forest", rf_val_pred),
                                      ("XGBoost", xgb_val_pred)]):
        vals = [
            accuracy_score(y_val, pred),
            precision_score(y_val, pred),
            recall_score(y_val, pred),
            f1_score(y_val, pred),
        ]
        ax.bar(x_pos + i * width - width / 2, vals, width, label=name)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([m.capitalize() for m in metric_names])
    ax.set_ylabel("Score")
    ax.set_title("Backorder Prediction — Model Comparison (Validation Set)")
    ax.legend()
    ax.set_ylim(0, 1.15)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    plt.tight_layout()
    plt.show()
    print("\n    ✓ 10_bop_model_comparison.png")

    # -------------------------------------------------------------------------
    # Final evaluation on held-out test set
    # -------------------------------------------------------------------------
    print("\n[5] Final evaluation on held-out test set …")

    # Drop rows in test where target is NaN or unmappable
    test_clean = test_df.dropna(subset=["went_on_backorder"]).copy()

    # Ensure target is integer (handles both pre-encoded 0/1 and string Yes/No)
    target_vals = test_clean["went_on_backorder"]
    if target_vals.dtype == object:
        test_clean["went_on_backorder"] = (
            target_vals.map({"Yes": 1, "No": 0}).fillna(0).astype(int)
        )
    else:
        test_clean["went_on_backorder"] = target_vals.fillna(0).astype(int)

    # Split features/target
    X_test_final = test_clean.drop(columns=["went_on_backorder"])
    y_test_final = test_clean["went_on_backorder"]

    # Align columns with training set and fill NaNs with training medians
    X_test_final = X_test_final.reindex(columns=X_tr.columns)
    for col in X_tr.columns:
        if X_test_final[col].isna().any():
            X_test_final[col] = X_test_final[col].fillna(train_medians[col])

    # Predictions
    rf_test_pred = rf.predict(X_test_final)
    xgb_test_pred = xgb_model.predict(X_test_final)

    # ---------------- RESULTS ----------------
    print("\n    Random Forest — Test Set")
    print(f"    Accuracy:  {accuracy_score(y_test_final, rf_test_pred):.4f}")
    print(f"    Precision: {precision_score(y_test_final, rf_test_pred):.4f}")
    print(f"    Recall:    {recall_score(y_test_final, rf_test_pred):.4f}")
    print(f"    F1:        {f1_score(y_test_final, rf_test_pred):.4f}")
    print(f"    Confusion Matrix:\n{confusion_matrix(y_test_final, rf_test_pred)}")

    print("\n    XGBoost — Test Set")
    print(f"    Accuracy:  {accuracy_score(y_test_final, xgb_test_pred):.4f}")
    print(f"    Precision: {precision_score(y_test_final, xgb_test_pred):.4f}")
    print(f"    Recall:    {recall_score(y_test_final, xgb_test_pred):.4f}")
    print(f"    F1:        {f1_score(y_test_final, xgb_test_pred):.4f}")
    print(f"    Confusion Matrix:\n{confusion_matrix(y_test_final, xgb_test_pred)}")



    # Test set confusion matrices side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (name, pred) in zip(axes, [("Random Forest", rf_test_pred),
                                        ("XGBoost", xgb_test_pred)]):
        ConfusionMatrixDisplay(
            confusion_matrix=confusion_matrix(y_test_final, pred),
            display_labels=["No Backorder", "Backorder"]
        ).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name} — Test Set Confusion Matrix")
    plt.tight_layout()
    plt.show()
    print("\n    ✓ 11_bop_confusion_matrices.png")

    # Feature importance comparison (RF vs XGB)
    top_n = 15
    fi_rf_dict = dict(fi_rf[:top_n])
    fi_xgb_dict = dict(fi_xgb[:top_n])
    all_top = list(dict.fromkeys(
        [f for f, _ in fi_rf[:top_n]] + [f for f, _ in fi_xgb[:top_n]]
    ))
    rf_vals = [fi_rf_dict.get(f, 0) for f in all_top]
    xgb_vals = [fi_xgb_dict.get(f, 0) for f in all_top]

    fig, ax = plt.subplots(figsize=(12, 7))
    y_pos = np.arange(len(all_top))
    ax.barh(y_pos + 0.2, rf_vals, 0.4, label="Random Forest", color="#1f77b4")
    ax.barh(y_pos - 0.2, xgb_vals, 0.4, label="XGBoost", color="#ff7f0e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(all_top)
    ax.set_xlabel("Feature Importance")
    ax.set_title("Backorder Prediction — Top Feature Importances")
    ax.legend()
    plt.tight_layout()
    plt.show()
    print("    ✓ 12_bop_feature_importance.png")

    print("\n" + "=" * 70)
    print("ALL DONE — close plot windows to continue")
    print("=" * 70)


# ───────────────────────────────────────────────────────────────────────────────
# Entry point
# ───────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    part1_iot_analysis()
    part2_backorder_prediction()