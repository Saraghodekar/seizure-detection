"""
model.py
Seizure Detection Analysis Tool
Sara V. Ghodekar

Trains a Random Forest classifier on the UCI Epileptic Seizure
Recognition dataset to distinguish seizure vs. non-seizure EEG patterns.
Includes feature engineering, hyperparameter tuning, and full evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, roc_auc_score, ConfusionMatrixDisplay,
    roc_curve
)

from data_pipeline import load_data, clean_data, engineer_features, SIGNAL_COLS


# =============================================================================
# CONFIGURATION
# =============================================================================

FEATURE_COLS = [
    "feat_mean", "feat_std", "feat_min", "feat_max",
    "feat_range", "feat_p25", "feat_p75", "feat_abs_mean", "feat_zcr"
]
TARGET = "label"


# =============================================================================
# PREPARE DATA
# =============================================================================

def prepare_data(df):
    """Split into features and target, stratified train/test split."""
    X = df[FEATURE_COLS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n[DATA SPLIT]")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples:     {len(X_test)}")
    print(f"  Seizure rate (test): {y_test.mean()*100:.1f}%")

    return X_train, X_test, y_train, y_test


# =============================================================================
# TRAINING
# =============================================================================

def train_baseline(X_train, y_train):
    """Train baseline Random Forest with default params."""
    print("\n[BASELINE MODEL — Random Forest]")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print("  Baseline model trained.")
    return model


def tune_hyperparameters(X_train, y_train):
    """GridSearchCV over key hyperparameters, optimizing F1."""
    print("\n[HYPERPARAMETER TUNING — GridSearchCV]")
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", "log2"],
    }
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    grid = GridSearchCV(rf, param_grid, cv=5, scoring="f1", n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    print(f"  Best params: {grid.best_params_}")
    print(f"  Best CV F1:  {grid.best_score_:.4f}")
    return grid.best_estimator_


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Full classification metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    f1  = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    print(f"\n[EVALUATION — {model_name}]")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Non-Seizure", "Seizure"]))
    return f1, roc, y_pred, y_prob


# =============================================================================
# PLOTS
# =============================================================================

def plot_confusion_matrix(y_test, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Non-Seizure", "Seizure"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.show()
    print("  Saved: outputs/confusion_matrix.png")


def plot_roc_curve(y_test, baseline_prob, tuned_prob):
    fig, ax = plt.subplots(figsize=(7, 5))
    for probs, label in [(baseline_prob, "Baseline RF"), (tuned_prob, "Tuned RF")]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Seizure Detection", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png", dpi=150)
    plt.show()
    print("  Saved: outputs/roc_curve.png")


def plot_feature_importance(model):
    importances = model.feature_importances_
    indices = np.argsort(importances)
    features = [FEATURE_COLS[i] for i in indices]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(features, importances[indices], color="steelblue")
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importances — Tuned Random Forest", fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=150)
    plt.show()
    print("  Saved: outputs/feature_importance.png")


def plot_eeg_samples(df, n=3):
    """Plot sample EEG recordings for seizure vs non-seizure."""
    fig, axes = plt.subplots(2, n, figsize=(14, 5), sharey=False)
    fig.suptitle("Sample EEG Recordings: Seizure vs Non-Seizure",
                 fontsize=13, fontweight="bold")

    seizure_samples = df[df["label"] == 1].head(n)
    normal_samples  = df[df["label"] == 0].head(n)

    for i, (_, row) in enumerate(seizure_samples.iterrows()):
        axes[0, i].plot(row[SIGNAL_COLS].values, color="crimson", linewidth=0.8)
        axes[0, i].set_title(f"Seizure #{i+1}", fontsize=10)
        axes[0, i].set_xlabel("Time point")
        axes[0, i].set_ylabel("Amplitude")

    for i, (_, row) in enumerate(normal_samples.iterrows()):
        axes[1, i].plot(row[SIGNAL_COLS].values, color="steelblue", linewidth=0.8)
        axes[1, i].set_title(f"Non-Seizure #{i+1}", fontsize=10)
        axes[1, i].set_xlabel("Time point")
        axes[1, i].set_ylabel("Amplitude")

    plt.tight_layout()
    plt.savefig("outputs/eeg_samples.png", dpi=150)
    plt.show()
    print("  Saved: outputs/eeg_samples.png")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)

    print("=" * 60)
    print("SEIZURE DETECTION — MODEL TRAINING & EVALUATION")
    print("UCI Epileptic Seizure Recognition Dataset")
    print("=" * 60)

    # Pipeline
    df = load_data("data/data.csv")
    df_clean, scaler = clean_data(df)
    df = engineer_features(df_clean)

    # Visualize raw EEG samples
    plot_eeg_samples(df_clean)

    # Prepare
    X_train, X_test, y_train, y_test = prepare_data(df)

    # Baseline
    baseline = train_baseline(X_train, y_train)
    baseline_f1, baseline_roc, baseline_pred, baseline_prob = evaluate_model(
        baseline, X_test, y_test, "Baseline RF"
    )

    # Tuned
    tuned = tune_hyperparameters(X_train, y_train)
    tuned_f1, tuned_roc, tuned_pred, tuned_prob = evaluate_model(
        tuned, X_test, y_test, "Tuned RF"
    )

    # Summary
    print(f"\n{'='*60}")
    print(f"RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"  Baseline F1:   {baseline_f1:.4f}")
    print(f"  Tuned F1:      {tuned_f1:.4f}")
    print(f"  Improvement:   +{tuned_f1 - baseline_f1:.4f}")
    print(f"  Baseline AUC:  {baseline_roc:.4f}")
    print(f"  Tuned AUC:     {tuned_roc:.4f}")

    # Plots
    plot_confusion_matrix(y_test, tuned_pred, "Tuned RF — Confusion Matrix")
    plot_roc_curve(y_test, baseline_prob, tuned_prob)
    plot_feature_importance(tuned)

    print("\n[DONE] All outputs saved to outputs/")
