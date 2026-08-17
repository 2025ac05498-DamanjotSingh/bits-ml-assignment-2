import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

st.set_page_config(
    page_title="Machine Learning Classification Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------------------------
# Available Models
# ---------------------------------------------------

MODEL_PATHS = {
    "Logistic Regression": "model/logistic_regression.joblib",
    "Decision Tree": "model/decision_tree.joblib",
    "KNN": "model/knn.joblib",
    "Gaussian Naive Bayes": "model/gaussian_naive_bayes.joblib",
    "Random Forest": "model/random_forest.joblib",
    "Gradient Boosting": "model/gradient_boosting.joblib"
}

# ---------------------------------------------------
# Sidebar
# ---------------------------------------------------

st.sidebar.title("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload test_data.csv",
    type=["csv"]
)

selected_model = st.sidebar.selectbox(
    "Select Model",
    list(MODEL_PATHS.keys())
)

# ---------------------------------------------------
# Title
# ---------------------------------------------------

st.title("Machine Learning Classification Dashboard")

st.write(
    """
Evaluate trained machine learning models on uploaded test data.
"""
)

# ---------------------------------------------------
# Load Uploaded Data
# ---------------------------------------------------

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    st.info("Using default test_data.csv")
    df = pd.read_csv("test_data.csv")

st.subheader("Dataset Overview")

col1, col2 = st.columns(2)

with col1:
    st.write(f"Rows : {df.shape[0]}")

with col2:
    st.write(f"Columns : {df.shape[1]}")

st.dataframe(df.head())

# ---------------------------------------------------
# Validate
# ---------------------------------------------------

if "target" not in df.columns:
    st.error("CSV must contain a 'target' column.")
    st.stop()

X = df.drop(columns=["target"])
y = df["target"]

# ---------------------------------------------------
# Load Model
# ---------------------------------------------------

model_path = MODEL_PATHS[selected_model]

if not os.path.exists(model_path):
    st.error(f"Model not found:\n{model_path}")
    st.stop()

model = joblib.load(model_path)

# ---------------------------------------------------
# Predictions
# ---------------------------------------------------

y_pred = model.predict(X)

y_prob = model.predict_proba(X)[:, 1]

# ---------------------------------------------------
# Metrics
# ---------------------------------------------------

accuracy = accuracy_score(y, y_pred)
auc = roc_auc_score(y, y_prob)
precision = precision_score(y, y_pred)
recall = recall_score(y, y_pred)
f1 = f1_score(y, y_pred)
mcc = matthews_corrcoef(y, y_pred)

st.subheader("Evaluation Metrics")

c1, c2, c3 = st.columns(3)

c1.metric("Accuracy", f"{accuracy:.4f}")
c2.metric("ROC-AUC", f"{auc:.4f}")
c3.metric("Precision", f"{precision:.4f}")

c4, c5, c6 = st.columns(3)

c4.metric("Recall", f"{recall:.4f}")
c5.metric("F1 Score", f"{f1:.4f}")
c6.metric("MCC", f"{mcc:.4f}")

# ---------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------

st.subheader("Confusion Matrix")

cm = confusion_matrix(y, y_pred)

fig, ax = plt.subplots(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"],
    ax=ax
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

# ---------------------------------------------------
# ROC Curve
# ---------------------------------------------------

st.subheader("ROC Curve")

fpr, tpr, _ = roc_curve(y, y_prob)

fig2, ax2 = plt.subplots(figsize=(6,5))

ax2.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
ax2.plot([0,1],[0,1],'--')

ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.set_title("ROC Curve")
ax2.legend()

st.pyplot(fig2)

# ---------------------------------------------------
# Classification Report
# ---------------------------------------------------

st.subheader("Classification Report")

report = classification_report(
    y,
    y_pred,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df)

# ---------------------------------------------------
# Prediction Sample
# ---------------------------------------------------

st.subheader("Prediction Sample")

prediction_df = X.copy()

prediction_df["Actual"] = y
prediction_df["Prediction"] = y_pred

st.dataframe(prediction_df.head(20))

# ---------------------------------------------------
# Footer
# ---------------------------------------------------

st.markdown("---")
st.caption(
    "BITS Pilani Machine Learning Assignment 2 | Streamlit Classification Dashboard"
)