Backorder Prediction — Improved Pipeline
Fixes applied:
  1. Threshold tuning via Precision-Recall curve (instead of default 0.5)
  2. PR-AUC as primary evaluation metric (better for class imbalance)
  3. Best threshold found on validation set, applied to test set
  4. Full confusion matrix + classification report at tuned threshold
Run: python backorder_prediction.py
"""
 
import warnings
warnings.filterwarnings("ignore")
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve, average_precision_score,
    classification_report,
)
import xgboost as xgb
 
 
# ─────────────────────────────────────────────────────────────────────────────
# HELPER — Find best threshold on validation set
# ─────────────────────────────────────────────────────────────────────────────
 
def find_best_threshold(model, X_val, y_val, model_name="Model"):
    """
    Sweep all thresholds from the PR curve and return the one
    that maximises F1 on the validation set.
    """
    proba = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, proba)
 
    # F1 at every threshold (avoid divide-by-zero)
    f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])
    best_f1 = f1_scores[best_idx]
 
    print(f"\n  {model_name} — best threshold: {best_threshold:.3f}")
    print(f"    At this threshold →  "
          f"Precision: {precisions[best_idx]:.3f}  "
          f"Recall: {recalls[best_idx]:.3f}  "
          f"F1: {best_f1:.3f}")
 
    return best_threshold, proba
 
 
def apply_threshold(proba, threshold):
    return (proba >= threshold).astype(int)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# HELPER — Plot Precision-Recall curves for both models
# ─────────────────────────────────────────────────────────────────────────────
 
def plot_pr_curves(y_true, rf_proba, xgb_proba, rf_thresh, xgb_thresh):
    fig, ax = plt.subplots(figsize=(9, 6))
 
    for proba, thresh, name, color in [
        (rf_proba,  rf_thresh,  "Random Forest", "#1f77b4"),
        (xgb_proba, xgb_thresh, "XGBoost",       "#ff7f0e"),
    ]:
        pr_auc = average_precision_score(y_true, proba)
        precisions, recalls, thresholds = precision_recall_curve(y_true, proba)
        ax.plot(recalls, precisions, color=color,
                label=f"{name}  (PR-AUC = {pr_auc:.3f})", linewidth=2)
 
        # Mark chosen threshold
        f1s = (2 * precisions * recalls) / (precisions + recalls + 1e-8)
        best_idx = int(np.argmax(f1s))
        ax.scatter(recalls[best_idx], precisions[best_idx],
                   color=color, s=120, zorder=5,
                   label=f"{name} best threshold ({thresh:.2f})")
 
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve — Backorder Prediction", fontsize=14)
    ax.legend(fontsize=9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    print("  ✓ PR curves plotted")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# HELPER — Plot confusion matrices side-by-side
# ─────────────────────────────────────────────────────────────────────────────
 
def plot_confusion_matrices(y_true, rf_pred, xgb_pred, title_suffix="Test Set"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (name, pred) in zip(axes, [("Random Forest", rf_pred),
                                        ("XGBoost", xgb_pred)]):
        ConfusionMatrixDisplay(
            confusion_matrix=confusion_matrix(y_true, pred),
            display_labels=["No Backorder", "Backorder"],
        ).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{name} — {title_suffix} Confusion Matrix")
    plt.tight_layout()
    plt.show()
    print("  ✓ Confusion matrices plotted")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# HELPER — Plot feature importances (RF vs XGB)
# ─────────────────────────────────────────────────────────────────────────────
 
def plot_feature_importances(feature_cols, rf_model, xgb_model, top_n=15):
    fi_rf  = dict(zip(feature_cols, rf_model.feature_importances_))
    fi_xgb = dict(zip(feature_cols, xgb_model.feature_importances_))
 
    top_rf  = sorted(fi_rf.items(),  key=lambda x: x[1], reverse=True)[:top_n]
    top_xgb = sorted(fi_xgb.items(), key=lambda x: x[1], reverse=True)[:top_n]
 
    # Union of top features, preserving order
    all_top = list(dict.fromkeys([f for f, _ in top_rf] + [f for f, _ in top_xgb]))
    rf_vals  = [fi_rf.get(f,  0) for f in all_top]
    xgb_vals = [fi_xgb.get(f, 0) for f in all_top]
 
    fig, ax = plt.subplots(figsize=(12, 7))
    y_pos = np.arange(len(all_top))
    ax.barh(y_pos + 0.2, rf_vals,  0.4, label="Random Forest", color="#1f77b4")
    ax.barh(y_pos - 0.2, xgb_vals, 0.4, label="XGBoost",       color="#ff7f0e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(all_top)
    ax.set_xlabel("Feature Importance")
    ax.set_title("Backorder Prediction — Top Feature Importances")
    ax.legend()
    plt.tight_layout()
    plt.show()
    print("  ✓ Feature importances plotted")
 
 
# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
 
def main():
    print("=" * 70)
    print("BACKORDER PREDICTION — IMPROVED PIPELINE")
    print("=" * 70)
 
    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("\n[1] Loading datasets …")
    train_df = pd.read_csv("Training_BOP.csv",  low_memory=False)
    test_df  = pd.read_csv("Testing_BOP.csv",   low_memory=False)
    print(f"    Training : {train_df.shape[0]:,} rows  |  {train_df.shape[1]} cols")
    print(f"    Testing  : {test_df.shape[0]:,}  rows  |  {test_df.shape[1]} cols")
 
    # Drop ID column
    train_df = train_df.drop(columns=["sku"], errors="ignore")
    test_df  = test_df.drop(columns=["sku"],  errors="ignore")
 
    # Drop rows where target is missing
    train_df = train_df.dropna(subset=["went_on_backorder"])
 
    # ── 2. Encode categoricals ────────────────────────────────────────────────
    print("\n[2] Encoding categorical columns …")
    bool_cols = ["deck_risk", "oe_constraint", "ppap_risk",
                 "stop_auto_buy", "rev_stop", "potential_issue"]
    for col in bool_cols:
        train_df[col] = train_df[col].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
        test_df[col]  = test_df[col].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
 
    # Encode target
    def encode_target(series):
        if series.dtype == object or str(series.dtype).startswith("string"):
            return series.map({"Yes": 1, "No": 0}).fillna(0).astype(int)
        return series.fillna(0).astype(int)
 
    train_df["went_on_backorder"] = encode_target(train_df["went_on_backorder"])
    test_df["went_on_backorder"]  = encode_target(test_df["went_on_backorder"])
 
    # ── 3. Impute NaNs with training medians (no leakage) ────────────────────
    print("\n[3] Imputing missing values with training medians …")
    train_medians = {}
    for col in train_df.columns:
        med = train_df[col].median()
        train_medians[col] = med
        if train_df[col].isna().any():
            train_df[col] = train_df[col].fillna(med)
        if col in test_df.columns and test_df[col].isna().any():
            test_df[col]  = test_df[col].fillna(med)
 
    # ── 4. Train / Validation split ───────────────────────────────────────────
    print("\n[4] Splitting training data …")
    X = train_df.drop(columns=["went_on_backorder"])
    y = train_df["went_on_backorder"]
 
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
 
    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())
    spw   = n_neg / n_pos
 
    print(f"    Train  : {len(X_tr):,}   |  Val: {len(X_val):,}")
    print(f"    Backorders in train : {n_pos:,} ({100*n_pos/len(y_tr):.2f}%)")
    print(f"    No-Backorder        : {n_neg:,} ({100*n_neg/len(y_tr):.2f}%)")
    print(f"    XGBoost scale_pos_weight: {spw:.1f}")
 
    # ── 5. Train models ───────────────────────────────────────────────────────
    print("\n[5] Training models …")
 
    print("    → Random Forest …")
    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_tr, y_tr)
    print("      ✓ Done")
 
    print("    → XGBoost …")
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        scale_pos_weight=spw,
        n_jobs=-1,
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )
    xgb_model.fit(X_tr, y_tr)
    print("      ✓ Done")
 
    # ── 6. Find best thresholds on VALIDATION set ─────────────────────────────
    print("\n[6] Finding best thresholds on validation set …")
    print("    (maximising F1 across all possible thresholds)\n")
 
    rf_thresh,  rf_val_proba  = find_best_threshold(rf,        X_val, y_val, "Random Forest")
    xgb_thresh, xgb_val_proba = find_best_threshold(xgb_model, X_val, y_val, "XGBoost")
 
    # ── 7. Validation set evaluation at tuned thresholds ─────────────────────
    print("\n[7] Validation set — results at tuned thresholds …")
 
    rf_val_pred  = apply_threshold(rf_val_proba,  rf_thresh)
    xgb_val_pred = apply_threshold(xgb_val_proba, xgb_thresh)
 
    for name, pred, proba in [
        ("Random Forest", rf_val_pred,  rf_val_proba),
        ("XGBoost",       xgb_val_pred, xgb_val_proba),
    ]:
        pr_auc = average_precision_score(y_val, proba)
        print(f"\n  ── {name} ──")
        print(f"  Accuracy  : {accuracy_score(y_val, pred):.4f}")
        print(f"  Precision : {precision_score(y_val, pred, zero_division=0):.4f}")
        print(f"  Recall    : {recall_score(y_val, pred, zero_division=0):.4f}")
        print(f"  F1        : {f1_score(y_val, pred, zero_division=0):.4f}")
        print(f"  PR-AUC    : {pr_auc:.4f}  ← primary metric for imbalanced data")
        print(f"  Confusion Matrix:\n{confusion_matrix(y_val, pred)}")
 
    # PR curves (validation)
    plot_pr_curves(y_val, rf_val_proba, xgb_val_proba, rf_thresh, xgb_thresh)
 
    # ── 8. Final evaluation on held-out TEST set ──────────────────────────────
    print("\n[8] Final evaluation on held-out TEST set …")
 
    test_clean = test_df.dropna(subset=["went_on_backorder"]).copy()
    test_clean["went_on_backorder"] = encode_target(test_clean["went_on_backorder"])
 
    X_test  = test_clean.drop(columns=["went_on_backorder"]).reindex(columns=X_tr.columns)
    y_test  = test_clean["went_on_backorder"]
 
    # Fill any remaining NaNs with training medians
    for col in X_tr.columns:
        if X_test[col].isna().any():
            X_test[col] = X_test[col].fillna(train_medians.get(col, 0))
 
    # Probabilities
    rf_test_proba  = rf.predict_proba(X_test)[:, 1]
    xgb_test_proba = xgb_model.predict_proba(X_test)[:, 1]
 
    # Apply thresholds found on validation set
    rf_test_pred  = apply_threshold(rf_test_proba,  rf_thresh)
    xgb_test_pred = apply_threshold(xgb_test_proba, xgb_thresh)
 
    print("\n  ── Results ──")
    for name, pred, proba in [
        ("Random Forest", rf_test_pred,  rf_test_proba),
        ("XGBoost",       xgb_test_pred, xgb_test_proba),
    ]:
        pr_auc = average_precision_score(y_test, proba)
        print(f"\n  {name}")
        print(f"  Accuracy  : {accuracy_score(y_test, pred):.4f}")
        print(f"  Precision : {precision_score(y_test, pred, zero_division=0):.4f}")
        print(f"  Recall    : {recall_score(y_test, pred, zero_division=0):.4f}")
        print(f"  F1        : {f1_score(y_test, pred, zero_division=0):.4f}")
        print(f"  PR-AUC    : {pr_auc:.4f}  ← primary metric for imbalanced data")
        print(f"\n  Classification Report:\n"
              f"{classification_report(y_test, pred, target_names=['No Backorder', 'Backorder'], zero_division=0)}")
 
    # ── 9. Visualisations ─────────────────────────────────────────────────────
    print("\n[9] Generating plots …")
 
    # Confusion matrices
    plot_confusion_matrices(y_test, rf_test_pred, xgb_test_pred, "Test Set")
 
    # PR curves on test set
    plot_pr_curves(y_test, rf_test_proba, xgb_test_proba, rf_thresh, xgb_thresh)
 
    # Feature importances
    plot_feature_importances(list(X_tr.columns), rf, xgb_model)
 
    # Metric comparison bar chart (test set)
    metric_names = ["Accuracy", "Precision", "Recall", "F1", "PR-AUC"]
    x_pos = np.arange(len(metric_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (name, pred, proba) in enumerate([
        ("Random Forest", rf_test_pred,  rf_test_proba),
        ("XGBoost",       xgb_test_pred, xgb_test_proba),
    ]):
        vals = [
            accuracy_score(y_test, pred),
            precision_score(y_test, pred, zero_division=0),
            recall_score(y_test, pred, zero_division=0),
            f1_score(y_test, pred, zero_division=0),
            average_precision_score(y_test, proba),
        ]
        ax.bar(x_pos + i * width - width / 2, vals, width, label=name)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metric_names)
    ax.set_ylabel("Score")
    ax.set_title("Backorder Prediction — Final Model Comparison (Test Set, Tuned Threshold)")
    ax.legend()
    ax.set_ylim(0, 1.15)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    plt.tight_layout()
    plt.show()
    print("  ✓ Metric comparison chart plotted")
 
    print("\n" + "=" * 70)
    print("DONE — All results above use tuned thresholds from validation set.")
    print("PR-AUC is the most reliable metric when data is heavily imbalanced.")
    print("=" * 70)
 
 
if __name__ == "__main__":
    main()
 