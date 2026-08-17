"""
ML Classification Explorer — Streamlit App
Dataset: Breast Cancer Wisconsin (UCI Machine Learning Repository)
Assignment 2 | M.Tech AIML/DSE | BITS Pilani WILP
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report,
    roc_curve
)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Classification Explorer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .metric-tile {
        border-radius: 10px;
        padding: 14px 10px;
        text-align: center;
        color: white;
        margin-bottom: 6px;
    }
    .metric-tile .val  { font-size: 1.7em; font-weight: 700; }
    .metric-tile .lbl  { font-size: 0.82em; opacity: 0.92; margin-top: 2px; }
    .winner-chip {
        display: inline-block;
        background: linear-gradient(135deg,#f5af19,#f12711);
        color: white; border-radius: 20px;
        padding: 4px 16px; font-weight: 700; font-size: 1em;
    }
    .section-title { border-left: 4px solid #4f8ef7; padding-left: 10px; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_COLOURS = {
    "Logistic Regression" : "#e74c3c",
    "Decision Tree"       : "#3498db",
    "K-Nearest Neighbor"  : "#2ecc71",
    "Naive Bayes"         : "#f39c12",
    "Random Forest"       : "#9b59b6",
}
TILE_BG = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6","#1abc9c"]

# ── Cached Training ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def build_models():
    raw = load_breast_cancer()
    X = pd.DataFrame(raw.data, columns=raw.feature_names)
    y = pd.Series(raw.target, name="target")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    sc = StandardScaler()
    Xtr_sc = sc.fit_transform(X_tr)

    classifiers = {
        "Logistic Regression" : LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "Decision Tree"       : DecisionTreeClassifier(max_depth=5, random_state=42),
        "K-Nearest Neighbor"  : KNeighborsClassifier(n_neighbors=7),
        "Naive Bayes"         : GaussianNB(),
        "Random Forest"       : RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42),
    }
    fitted = {}
    for name, clf in classifiers.items():
        clf.fit(Xtr_sc, y_tr)
        fitted[name] = clf

    return fitted, sc, list(raw.feature_names), list(raw.target_names)


# ── Metric Helpers ────────────────────────────────────────────────────────────
def compute_all_metrics(y_true, y_pred, y_prob):
    return {
        "Accuracy"  : round(accuracy_score(y_true, y_pred),        4),
        "AUC"       : round(roc_auc_score(y_true, y_prob),         4),
        "Precision" : round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall"    : round(recall_score(y_true, y_pred, zero_division=0),    4),
        "F1 Score"  : round(f1_score(y_true, y_pred, zero_division=0),        4),
        "MCC"       : round(matthews_corrcoef(y_true, y_pred),      4),
    }


# ── Plot Helpers ──────────────────────────────────────────────────────────────
def fig_confusion(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, ax=ax)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def fig_roc_all(models, X_sc, y_true, highlight=None):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, clf in models.items():
        prob = clf.predict_proba(X_sc)[:, 1]
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc = roc_auc_score(y_true, prob)
        lw    = 2.5 if (highlight is None or name == highlight) else 1.0
        alpha = 0.95 if (highlight is None or name == highlight) else 0.25
        ax.plot(fpr, tpr, color=MODEL_COLOURS[name], lw=lw, alpha=alpha,
                label=f"{name} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.04)
    ax.set_xlabel("False Positive Rate", fontsize=10)
    ax.set_ylabel("True Positive Rate", fontsize=10)
    ax.set_title("ROC Curves — All Models", fontsize=12, fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def fig_bar_comparison(all_res):
    metrics  = ["Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC"]
    df       = pd.DataFrame(all_res).T[metrics].astype(float)
    n_models = len(df)
    n_met    = len(metrics)
    x        = np.arange(n_models)
    width    = 0.13
    colours  = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6","#1abc9c"]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, (met, col) in enumerate(zip(metrics, colours)):
        ax.bar(x + i * width, df[met], width, label=met, color=col, alpha=0.85)

    ax.set_xticks(x + width * (n_met / 2 - 0.5))
    ax.set_xticklabels(df.index, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("All-Model Metric Comparison", fontsize=12, fontweight="bold")
    ax.legend(ncol=3, fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def fig_feature_importance(clf, feature_names, model_name, top_n=10):
    importances = clf.feature_importances_
    series = pd.Series(importances, index=feature_names).nlargest(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    series.plot(kind="barh", ax=ax, color="#3498db", alpha=0.82)
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


# ═════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
st.sidebar.title("⚙️ Settings")
st.sidebar.markdown("**Dataset:** Breast Cancer Wisconsin (UCI)")
st.sidebar.markdown("**Task:** Binary Classification (Malignant / Benign)")
st.sidebar.markdown("**Features:** 30  ·  **Instances:** 569")
st.sidebar.markdown("---")

selected_model = st.sidebar.selectbox(
    "Select Classification Model",
    list(MODEL_COLOURS.keys()),
)

show_comparison = st.sidebar.checkbox("Show All-Models Comparison", value=True)
show_roc        = st.sidebar.checkbox("Show ROC Curves", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset Info**")
st.sidebar.info(
    "Features are computed from digitised images of fine needle aspirates (FNA) "
    "of breast masses — describing cell nuclei characteristics.\n\n"
    "**0 = Malignant  |  1 = Benign**"
)

# ═════════════════════════════════════════════════════════════════════════════
#  HEADER
# ═════════════════════════════════════════════════════════════════════════════
st.title("🔬 ML Classification Explorer")
st.markdown(
    "**Breast Cancer Wisconsin Dataset** — 5 Classifiers · 6 Metrics · Interactive Dashboard"
)
st.markdown("---")

# Train models (cached after first run)
with st.spinner("Initialising models …"):
    trained_models, scaler, feature_names, class_names = build_models()

# ═════════════════════════════════════════════════════════════════════════════
#  FILE UPLOAD
# ═════════════════════════════════════════════════════════════════════════════
st.markdown('<h3 class="section-title">📂 Upload Test Data (CSV)</h3>', unsafe_allow_html=True)

col_up, col_hint = st.columns([2, 1])
with col_up:
    uploaded = st.file_uploader(
        "Choose test_data.csv",
        type=["csv"],
        help="Upload the test_data.csv from the GitHub repository",
    )
with col_hint:
    st.info(
        "**Expected format**\n"
        "- 30 Breast Cancer feature columns\n"
        "- 1 `target` column (0 = malignant, 1 = benign)\n\n"
        "Use the `test_data.csv` from the repo."
    )

# ═════════════════════════════════════════════════════════════════════════════
#  MAIN ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
if uploaded is not None:
    df = pd.read_csv(uploaded)

    if "target" not in df.columns:
        st.error("The CSV must contain a `target` column. Please re-upload the correct file.")
        st.stop()

    y_true = df["target"].values
    missing = [f for f in feature_names if f not in df.columns]
    if missing:
        st.warning(f"{len(missing)} expected feature column(s) not found. "
                   "Using all non-target columns as features.")
        X_raw = df.drop("target", axis=1)
    else:
        X_raw = df[feature_names]

    X_sc = scaler.transform(X_raw)

    st.success(f"Loaded **{len(df)} rows · {X_raw.shape[1]} features** from uploaded file.")

    with st.expander("Preview uploaded data (first 8 rows)"):
        st.dataframe(df.head(8), use_container_width=True)
        dist = pd.Series(y_true).value_counts().rename({0: "Malignant (0)", 1: "Benign (1)"})
        st.write("Class distribution:", dist.to_dict())

    st.markdown("---")

    # Evaluate every model
    all_results = {}
    for name, clf in trained_models.items():
        yp   = clf.predict(X_sc)
        prob = clf.predict_proba(X_sc)[:, 1]
        all_results[name] = compute_all_metrics(y_true, yp, prob)

    # ── SELECTED MODEL DETAIL ─────────────────────────────────────────────────
    st.markdown(f'<h3 class="section-title">📊 {selected_model} — Detailed Results</h3>',
                unsafe_allow_html=True)

    clf_sel  = trained_models[selected_model]
    y_pred   = clf_sel.predict(X_sc)
    y_prob   = clf_sel.predict_proba(X_sc)[:, 1]
    metrics  = all_results[selected_model]

    # Metric tiles
    cols = st.columns(6)
    for col, (k, v), bg in zip(cols, metrics.items(), TILE_BG):
        with col:
            st.markdown(
                f'<div class="metric-tile" style="background:{bg};">'
                f'<div class="val">{v:.3f}</div>'
                f'<div class="lbl">{k}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion Matrix")
        st.pyplot(fig_confusion(y_true, y_pred, class_names), use_container_width=True)
    with c2:
        st.subheader("Classification Report")
        rep = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        rep_df = pd.DataFrame(rep).T
        st.dataframe(rep_df.style.format("{:.3f}"), use_container_width=True)

    # Feature importance (tree-based models only)
    if selected_model in ("Decision Tree", "Random Forest"):
        st.subheader("Feature Importances")
        st.pyplot(fig_feature_importance(clf_sel, feature_names, selected_model),
                  use_container_width=True)

    st.markdown("---")

    # ── ALL MODELS COMPARISON ─────────────────────────────────────────────────
    if show_comparison:
        st.markdown('<h3 class="section-title">📈 All Models — Comparison</h3>',
                    unsafe_allow_html=True)

        res_df = pd.DataFrame(all_results).T
        best   = res_df["F1 Score"].idxmax()

        st.dataframe(
            res_df.style
                  .highlight_max(axis=0, color="#d4f7d4")
                  .format("{:.4f}"),
            use_container_width=True,
        )
        st.markdown(
            f"**Best Model (by F1 Score):** "
            f"<span class='winner-chip'>🏆 {best}</span>",
            unsafe_allow_html=True,
        )

        st.markdown("")
        bc1, bc2 = st.columns([3, 2])
        with bc1:
            st.subheader("Metric Bar Chart")
            st.pyplot(fig_bar_comparison(all_results), use_container_width=True)
        with bc2:
            if show_roc:
                st.subheader("ROC Curves")
                st.pyplot(fig_roc_all(trained_models, X_sc, y_true, selected_model),
                          use_container_width=True)

else:
    # Landing state — no file uploaded yet
    st.info("Upload `test_data.csv` (from the GitHub repository) to run the classifiers.")

    lc1, lc2, lc3, lc4 = st.columns(4)
    lc1.metric("Dataset Samples", "569")
    lc2.metric("Features", "30")
    lc3.metric("Classes", "2  (Binary)")
    lc4.metric("Models", "5")

    st.markdown("### Quick Start")
    st.markdown("""
1. Clone or download the GitHub repository.
2. Find **`test_data.csv`** in the root folder.
3. Upload it using the uploader above.
4. Choose a classifier from the sidebar and explore the results.
""")

    st.markdown("### Models implemented")
    for m, col in MODEL_COLOURS.items():
        st.markdown(f"- **{m}**")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<small>Assignment 2 · M.Tech AIML/DSE · BITS Pilani WILP · "
    "Dataset: Breast Cancer Wisconsin — UCI Machine Learning Repository</small>",
    unsafe_allow_html=True,
)
