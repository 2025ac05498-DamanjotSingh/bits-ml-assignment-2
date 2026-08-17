"""
train_and_eval.py

Description:
------------
Loads the Breast Cancer Wisconsin dataset, trains six classification
models, evaluates them using multiple metrics, saves trained models,
and exports the test dataset for Streamlit evaluation.
"""

import os
import joblib
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score
)

RANDOM_STATE = 42

MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)


# -----------------------------------------------------
# Load Dataset
# -----------------------------------------------------

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print("=" * 60)
print("Dataset Information")
print("=" * 60)
print(f"Rows    : {X.shape[0]}")
print(f"Features: {X.shape[1]}")
print()


# -----------------------------------------------------
# Train Test Split
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

# Save test data for Streamlit

test_df = X_test.copy()
test_df["target"] = y_test.values
test_df.to_csv("test_data.csv", index=False)

print("Saved test_data.csv")


# -----------------------------------------------------
# Define Models
# -----------------------------------------------------

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000
        ))
    ]),

    "Decision Tree": Pipeline([
        ("model", DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(
            n_neighbors=5
        ))
    ]),

    "Gaussian Naive Bayes": Pipeline([
        ("scaler", StandardScaler()),
        ("model", GaussianNB())
    ]),

    "Random Forest": Pipeline([
        ("model", RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE
        ))
    ]),

    "Gradient Boosting": Pipeline([
        ("model", GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ))
    ])
}


# -----------------------------------------------------
# Train and Evaluate
# -----------------------------------------------------

results = []

print("\nTraining Models...\n")

for model_name, pipeline in models.items():

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    precision = precision_score(
        y_test,
        predictions
    )

    recall = recall_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions
    )

    mcc = matthews_corrcoef(
        y_test,
        predictions
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "AUC": auc,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "MCC": mcc
    })

    filename = model_name.lower().replace(" ", "_") + ".joblib"

    joblib.dump(
        pipeline,
        os.path.join(MODEL_DIR, filename)
    )

    print(f"Saved {filename}")


# -----------------------------------------------------
# Results Table
# -----------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

pd.set_option("display.max_columns", None)
pd.set_option("display.precision", 4)

print("\n")
print("=" * 90)
print("MODEL PERFORMANCE")
print("=" * 90)

print(results_df.to_markdown(index=False))

print("\nResults saved successfully.")
print(f"Models saved inside '{MODEL_DIR}/'")
print("test_data.csv generated successfully.")

# Optional:
results_df.to_csv("model_performance.csv", index=False)
print("model_performance.csv saved.")