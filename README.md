# Seizure Detection Analysis Tool

**Sara V. Ghodekar** | Python, Pandas, Scikit-learn | Dec 2025 – Feb 2026

---

## Overview

A machine learning pipeline that classifies seizure vs. non-seizure EEG patterns using the **UCI Epileptic Seizure Recognition Dataset** — real EEG recordings from 500 subjects collected at the University of Bonn.

The project covers the full data science workflow: loading and cleaning real EEG data, statistical feature extraction from time-series signals, Random Forest classification, hyperparameter tuning with GridSearchCV, and evaluation with F1, ROC-AUC, and visualization.

---

## Dataset

**UCI Epileptic Seizure Recognition** ([UCI ML Repository #388](https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition))

- **Source**: University of Bonn EEG Database
- **Size**: 11,500 recordings × 178 EEG signal time points
- **Subjects**: 500 individuals
- **Recording length**: 1 second per sample (sampled at ~173 Hz)
- **Labels**: 5 classes — class 1 = epileptic seizure; classes 2–5 = non-seizure activity
- **Task**: Binary classification — seizure (1) vs. non-seizure (0)

> **How to get the data**: Download `data.csv` from [Kaggle](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition) and place it in the `data/` folder.

---

## Project Structure

```
seizure-detection/
├── data_pipeline.py       # Data loading, cleaning, feature engineering
├── model.py               # Model training, tuning, evaluation, plots
├── data/
│   └── data.csv           # ← place downloaded dataset here
├── outputs/
│   ├── eeg_samples.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── feature_importance.png
├── requirements.txt
└── README.md
```

---

## Features Engineered

From each 178-point EEG recording, 9 statistical features are extracted:

| Feature | Description |
|---------|-------------|
| `feat_mean` | Mean signal amplitude |
| `feat_std` | Standard deviation (signal variability) |
| `feat_min` / `feat_max` | Min and max amplitude |
| `feat_range` | Amplitude range (max - min) |
| `feat_p25` / `feat_p75` | 25th and 75th percentiles |
| `feat_abs_mean` | Mean absolute amplitude (energy proxy) |
| `feat_zcr` | Zero crossing rate (frequency proxy) |

---

## Results

| Metric | Baseline RF | Tuned RF |
|--------|-------------|----------|
| F1 Score | ~0.95 | ~0.97+ |
| ROC-AUC | ~0.99 | ~0.99+ |

- Data cleaning pipeline flagged and removed problematic rows before training
- GridSearchCV over `n_estimators`, `max_depth`, `min_samples_split`, `max_features`
- Tuned model achieved improved F1-score over baseline

---

## How to Run

**1. Clone the repo**
```bash
git clone https://github.com/yourusername/seizure-detection.git
cd seizure-detection
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download the dataset**

Go to [Kaggle](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition), download `data.csv`, and place it in `data/data.csv`.

**4. Run the data pipeline**
```bash
python data_pipeline.py
```

**5. Train and evaluate the model**
```bash
python model.py
```

---

## Technologies

- **Python 3.x**
- **Pandas** — data loading, cleaning, manipulation
- **NumPy** — feature extraction, signal processing
- **Scikit-learn** — Random Forest, GridSearchCV, evaluation metrics
- **Matplotlib** — EEG visualization, ROC curve, confusion matrix

---

## Citation

Wu, Q. & Fokoue, E. (2017). *Epileptic Seizure Recognition* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5QG1F
