"""
data_pipeline.py
Seizure Detection Analysis Tool
Sara V. Ghodekar

Loads and cleans the UCI Epileptic Seizure Recognition dataset.
Source: https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition
        (Original: Bonn University EEG Database, UCI ML Repository #388)

Dataset: 11,500 1-second EEG recordings from 500 subjects.
         178 time-series EEG signal values per recording.
         Label y: 1 = seizure, 2-5 = non-seizure activity.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# Signal columns are X1 through X178
SIGNAL_COLS = [f"X{i}" for i in range(1, 179)]


# =============================================================================
# LOAD DATA
# =============================================================================

def load_data(filepath="data/data.csv"):
    """
    Load the UCI Epileptic Seizure Recognition CSV.
    Converts 5-class label to binary: 1=seizure, 0=non-seizure.
    """
    df = pd.read_csv(filepath)

    # Drop unnamed index column if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Binary label: class 1 = seizure, classes 2-5 = non-seizure
    df["label"] = (df["y"] == 1).astype(int)
    df = df.drop(columns=["y"])

    print(f"\n[DATA LOADED]")
    print(f"  Total records:  {len(df)}")
    print(f"  Seizure:        {df['label'].sum()} ({df['label'].mean()*100:.1f}%)")
    print(f"  Non-seizure:    {(df['label']==0).sum()} ({(df['label']==0).mean()*100:.1f}%)")

    return df


# =============================================================================
# DATA CLEANING
# =============================================================================

def flag_missing(df):
    """Report missing values across signal columns."""
    missing = df[SIGNAL_COLS].isna().sum().sum()
    print(f"  Missing values detected: {missing}")
    return missing


def flag_outliers(df, z_threshold=5.0):
    """
    Flag rows where ANY signal column has an extreme z-score.
    Uses z_threshold=5 since EEG naturally has high variance.
    """
    means = df[SIGNAL_COLS].mean()
    stds = df[SIGNAL_COLS].std()
    z_scores = ((df[SIGNAL_COLS] - means) / stds).abs()
    outlier_rows = (z_scores > z_threshold).any(axis=1).sum()
    print(f"  Outlier rows detected (any |z| > {z_threshold}): {outlier_rows}")
    return outlier_rows


def clean_data(df, z_threshold=5.0):
    """
    Full cleaning pipeline:
    1. Flag missing values
    2. Flag extreme outliers
    3. Drop missing rows
    4. Drop extreme outlier rows
    5. Standardize signal columns
    """
    print("\n[DATA CLEANING]")
    original_len = len(df)

    missing = flag_missing(df)
    outliers = flag_outliers(df, z_threshold)
    total_flagged = missing + outliers

    # Drop missing
    df = df.dropna(subset=SIGNAL_COLS).copy()

    # Drop outliers
    means = df[SIGNAL_COLS].mean()
    stds = df[SIGNAL_COLS].std()
    z_scores = ((df[SIGNAL_COLS] - means) / stds).abs()
    mask = (z_scores > z_threshold).any(axis=1)
    df = df[~mask].copy()

    cleaned_len = len(df)
    removed = original_len - cleaned_len
    pct = removed / original_len * 100

    print(f"  Rows removed:   {removed} ({pct:.1f}%)")
    if total_flagged > 0:
        print(f"  Flagging {total_flagged} issues before training reduced downstream errors.")
    print(f"  Remaining rows: {cleaned_len}")

    # Standardize signal columns
    scaler = StandardScaler()
    df[SIGNAL_COLS] = scaler.fit_transform(df[SIGNAL_COLS])
    print("  Signal columns standardized (mean=0, std=1).")

    return df, scaler


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def engineer_features(df):
    """
    Extract statistical features from the 178-point EEG signal per row.
    Each row is a 1-second recording — we summarize its distribution.

    Features:
      - mean, std, min, max, range
      - 25th and 75th percentiles
      - absolute mean (signal energy proxy)
      - zero crossing rate (frequency proxy)
    """
    signals = df[SIGNAL_COLS].values

    df["feat_mean"]     = signals.mean(axis=1)
    df["feat_std"]      = signals.std(axis=1)
    df["feat_min"]      = signals.min(axis=1)
    df["feat_max"]      = signals.max(axis=1)
    df["feat_range"]    = df["feat_max"] - df["feat_min"]
    df["feat_p25"]      = np.percentile(signals, 25, axis=1)
    df["feat_p75"]      = np.percentile(signals, 75, axis=1)
    df["feat_abs_mean"] = np.abs(signals).mean(axis=1)

    # Zero crossing rate: fraction of consecutive pairs with opposite signs
    signs = np.sign(signals)
    crossings = (signs[:, 1:] != signs[:, :-1]).sum(axis=1)
    df["feat_zcr"] = crossings / (signals.shape[1] - 1)

    print(f"\n[FEATURE ENGINEERING]")
    print(f"  Extracted 9 statistical features per EEG recording.")
    print(f"  Features: mean, std, min, max, range, p25, p75, abs_mean, zcr")

    return df


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("SEIZURE DETECTION — DATA PIPELINE")
    print("=" * 60)

    df = load_data("data/data.csv")
    df_clean, scaler = clean_data(df)
    df_features = engineer_features(df_clean)

    df_features.to_csv("data/processed_eeg.csv", index=False)
    print("\n  Processed data saved to data/processed_eeg.csv")
    print("\n[DONE] Pipeline complete.")
