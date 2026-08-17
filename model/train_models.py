"""
Breast Cancer Wisconsin - ML Classification Models
Dataset Source: UCI Machine Learning Repository (via sklearn)
Features: 30 | Instances: 569 | Task: Binary Classification
"""

import numpy as np
import pandas as pd
import os
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)

# ── Load Dataset ──────────────────────────────────────────────────────────────
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

print("=" * 60)
print("DATASET: Breast Cancer Wisconsin (UCI ML Repository)")
print("=" * 60)
print(f"Total samples  : {X.shape[0]}")
print(f"Total features : {X.shape[1]}")
print(f"Classes        : {list(data.target_names)}  (0=malignant, 1=benign)")
print(f"Class dist     : {y.value_counts().to_dict()}\n")

# ── Train / Test Split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}\n")

# Save test data (features + target) for Streamlit upload
test_df = pd.concat(
    [X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1
)
out_path = os.path.join(os.path.dirname(__file__), '..', 'test_data.csv')
test_df.to_csv(out_path, index=False)
print(f"Test data saved -> test_data.csv  ({test_df.shape})\n")

# ── Feature Scaling ───────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Models ────────────────────────────────────────────────────────────────────
models = {
    "Logistic Regression" : LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "Decision Tree"       : DecisionTreeClassifier(max_depth=5, random_state=42),
    "K-Nearest Neighbor"  : KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes"         : GaussianNB(),
    "Random Forest"       : RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42),
}

# ── Train & Evaluate ──────────────────────────────────────────────────────────
results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]

    results[name] = {
        "Accuracy"  : accuracy_score(y_test, y_pred),
        "AUC"       : roc_auc_score(y_test, y_prob),
        "Precision" : precision_score(y_test, y_pred, zero_division=0),
        "Recall"    : recall_score(y_test, y_pred, zero_division=0),
        "F1 Score"  : f1_score(y_test, y_pred, zero_division=0),
        "MCC"       : matthews_corrcoef(y_test, y_pred),
    }

    print(f"── {name}")
    for metric, val in results[name].items():
        print(f"   {metric:<12}: {val:.4f}")
    print()

# ── Comparison Table ──────────────────────────────────────────────────────────
print("=" * 75)
print("MODEL COMPARISON TABLE")
print("=" * 75)
comp = pd.DataFrame(results).T
comp.index.name = "Model"
print(comp.round(4).to_string())
print()

best = comp["F1 Score"].idxmax()
print(f"Overall Winner (by F1 Score): {best}")
print("=" * 75)
