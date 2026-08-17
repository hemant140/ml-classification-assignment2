# ML Classification Explorer — Breast Cancer Wisconsin

**Assignment 2 · M.Tech AIML/DSE · BITS Pilani WILP**

---

## Problem Statement

Breast cancer is one of the most prevalent cancers worldwide. Early and accurate diagnosis is critical for patient survival. This project implements five classical machine learning classifiers to distinguish between **malignant (cancerous)** and **benign (non-cancerous)** breast tumours based on features extracted from digitised images of fine needle aspirates (FNA) of breast masses.

---

## Dataset Description

| Property          | Value                                           |
|-------------------|-------------------------------------------------|
| **Name**          | Breast Cancer Wisconsin (Diagnostic)            |
| **Source**        | UCI Machine Learning Repository (via sklearn)   |
| **Task**          | Binary Classification                           |
| **Total Samples** | 569                                             |
| **Total Features**| 30 (all numeric)                                |
| **Classes**       | 0 = Malignant (212 samples), 1 = Benign (357 samples) |
| **Train / Test**  | 455 / 114 (80/20 stratified split, seed = 42)   |

### Feature Description

Ten real-valued features are computed for each cell nucleus:

- radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension

For each feature the **mean**, **standard error**, and **worst** (largest) value across all nuclei in the image are recorded, giving **30 features** total.

All features are scaled with `StandardScaler` before training and inference.

---

## GitHub Repository Link

> _Add your GitHub repository URL here after pushing the code._

The repository contains:
```
├── app.py               ← Streamlit application
├── requirements.txt     ← Python dependencies
├── README.md            ← This file
├── test_data.csv        ← 114-sample test split (features + target)
└── model/
    └── train_models.py  ← Training script with full evaluation output
```

---

## Models Used

### Evaluation Metrics Comparison Table

| ML Model Name        | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
|----------------------|----------|--------|-----------|--------|--------|--------|
| Logistic Regression  | 0.9825   | 0.9954 | 0.9861    | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree        | 0.9211   | 0.9163 | 0.9565    | 0.9167 | 0.9362 | 0.8341 |
| K-Nearest Neighbor   | 0.9737   | 0.9884 | 0.9600    | 1.0000 | 0.9796 | 0.9442 |
| Naive Bayes          | 0.9298   | 0.9868 | 0.9444    | 0.9444 | 0.9444 | 0.8492 |
| Random Forest        | 0.9561   | 0.9931 | 0.9589    | 0.9722 | 0.9655 | 0.9054 |

> Evaluation performed on 114 held-out test samples.  
> AUC = Area Under ROC Curve (binary, positive class = benign).  
> Precision / Recall / F1 computed for the positive (benign) class.  
> MCC = Matthews Correlation Coefficient.

---

### Model Observations

| ML Model Name       | Observation about model performance |
|---------------------|--------------------------------------|
| **Logistic Regression** | Best overall performer on this dataset. Accuracy 98.25%, F1 0.9861, MCC 0.9623. The linearly separable nature of the breast cancer feature space suits logistic regression extremely well. With proper feature scaling the decision boundary cleanly separates malignant from benign cases, yielding near-perfect precision and recall. |
| **Decision Tree**       | Weakest performer among the five models (Accuracy 92.11%, F1 0.9362, MCC 0.8341). Although max_depth=5 was set to prevent gross overfitting, the model still tends to create slightly over-specialised splits. Its AUC of 0.9163 is notably lower than other models, indicating weaker probability calibration. Good for interpretability but trades accuracy for it. |
| **K-Nearest Neighbor**  | Strong performer with Accuracy 97.37% and a perfect Recall of 1.000 — meaning it missed zero malignant cases in the test set. This is highly desirable in a medical context where false negatives (missing cancer) are dangerous. Its AUC of 0.9884 is also excellent. Slightly lower precision (0.96) implies a few extra benign cases were flagged, which is the preferred trade-off here. |
| **Naive Bayes**         | Despite the conditional independence assumption rarely holding in practice, GaussianNB achieves Accuracy 92.98% and an AUC of 0.9868. This high AUC relative to accuracy suggests the model ranks samples well even when its hard-threshold predictions are occasionally wrong. Fast training makes it a useful baseline. |
| **Random Forest**       | Robust ensemble model — Accuracy 95.61%, F1 0.9655, MCC 0.9054. Its AUC of 0.9931 is second only to Logistic Regression. Aggregating 150 decision trees significantly reduces the variance seen in the single Decision Tree. Provides feature importance scores, offering additional interpretability alongside solid performance. |
| **Overall Winner**      | **Logistic Regression** — highest F1 (0.9861), highest Accuracy (98.25%), highest AUC (0.9954), and highest MCC (0.9623). The well-separated, scaled, numeric feature space of the Breast Cancer dataset aligns perfectly with logistic regression's inductive bias. |

---

## Streamlit App Features

The deployed app includes:

- **CSV Upload** — upload `test_data.csv` to run live predictions
- **Model Selection Dropdown** — choose any of the 5 classifiers from the sidebar
- **Evaluation Metrics Display** — colour-coded tiles for all 6 metrics
- **Confusion Matrix** — heatmap with actual vs. predicted class counts
- **Classification Report** — per-class precision, recall, F1, support
- **Feature Importance** — horizontal bar chart for tree-based models
- **All-Models Comparison Table** — side-by-side metrics with best-value highlighting
- **ROC Curves** — overlaid curves for all 5 models
- **Grouped Bar Chart** — visual comparison of all metrics across models

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone <your-github-repo-url>
cd <repo-folder>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py
```

---

## Live Streamlit App

> _Add your Streamlit Community Cloud deployment URL here._

---

*BITS Pilani WILP · NSP4 · Machine Learning · Assignment 2*
