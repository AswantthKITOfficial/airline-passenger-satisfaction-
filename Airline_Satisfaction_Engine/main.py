"""
Airline Satisfaction Engine
Run: python main.py

This script:
1. Loads and prepares the supplied airline passenger dataset.
2. Trains Naive Bayes and Decision Tree baseline models.
3. Performs K-Means clustering and PCA visualization.
4. Tunes an XGBoost boosting model using 5-fold cross-validation.
5. Saves the best model, input metadata, charts and comparison table.
"""

from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans

from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "airline_passenger_satisfaction.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "satisfaction"
RANDOM_STATE = 42

def make_preprocessor(numeric_columns, categorical_columns):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])

def main():
    print("=" * 65)
    print("AIRLINE SATISFACTION ENGINE - MODEL TRAINING")
    print("=" * 65)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place airline_passenger_satisfaction.csv inside the dataset folder."
        )

    df = pd.read_csv(DATA_PATH)
    print(f"\nDataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")

    # Remove the dataset's row-index column if present.
    df = df.drop(columns=["Unnamed: 0", "id"], errors="ignore")
    df = df.dropna(subset=[TARGET]).copy()

    # Convert target labels into 0 and 1.
    target_map = {
        "satisfied": 1,
        "neutral or dissatisfied": 0,
    }
    df[TARGET] = (
        df[TARGET].astype(str).str.strip().str.lower().map(target_map)
    )
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=np.number).columns.tolist()

    print(f"Input features: {X.shape[1]}")
    print(f"Numeric features: {len(numeric_columns)}")
    print(f"Categorical features: {len(categorical_columns)}")
    print(f"Missing values before imputation: {int(X.isna().sum().sum()):,}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"\nTraining rows: {len(X_train):,}")
    print(f"Testing rows: {len(X_test):,}")

    # Save feature metadata for the Streamlit form.
    feature_metadata = {"features": []}
    for column in X.columns:
        if column in numeric_columns:
            series = pd.to_numeric(X_train[column], errors="coerce")
            default = float(series.median())
            feature_metadata["features"].append({
                "name": column,
                "type": "numeric",
                "minimum": float(series.min()),
                "maximum": float(series.max()),
                "default": default,
                "step": 1.0 if pd.api.types.is_integer_dtype(X_train[column]) else 0.5,
            })
        else:
            values = sorted(X_train[column].dropna().astype(str).unique().tolist())
            mode_values = X_train[column].dropna().astype(str).mode()
            default = str(mode_values.iloc[0]) if not mode_values.empty else values[0]
            feature_metadata["features"].append({
                "name": column,
                "type": "categorical",
                "options": values,
                "default": default,
            })

    with open(ROOT / "feature_metadata.json", "w", encoding="utf-8") as file:
        json.dump(feature_metadata, file, indent=4)

    preprocessor = make_preprocessor(numeric_columns, categorical_columns)

    # Step 1 & 2: Baseline supervised models.
    baseline_models = {
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            min_samples_leaf=2,
        ),
    }

    results = []
    print("\n--- BASELINE MODEL TRAINING ---")
    for model_name, classifier in baseline_models.items():
        pipeline = Pipeline([
            ("preprocessing", make_preprocessor(numeric_columns, categorical_columns)),
            ("classifier", classifier),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        row = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "F1 Score": f1_score(y_test, predictions),
            "Recall": recall_score(y_test, predictions),
        }
        results.append(row)
        print(
            f"{model_name}: Accuracy={row['Accuracy']:.4f}, "
            f"F1={row['F1 Score']:.4f}, Recall={row['Recall']:.4f}"
        )

    # Step 3A: K-Means clustering and PCA on a sample of training inputs.
    print("\n--- UNSUPERVISED LEARNING: K-MEANS + PCA ---")
    cluster_sample = X_train.sample(
        n=min(10000, len(X_train)),
        random_state=RANDOM_STATE,
    )
    cluster_preprocessor = make_preprocessor(numeric_columns, categorical_columns)
    cluster_matrix = cluster_preprocessor.fit_transform(cluster_sample)
    if hasattr(cluster_matrix, "toarray"):
        cluster_matrix = cluster_matrix.toarray()

    kmeans = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10)
    cluster_labels = kmeans.fit_predict(cluster_matrix)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    reduced = pca.fit_transform(cluster_matrix)

    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        reduced[:, 0], reduced[:, 1],
        c=cluster_labels, cmap="viridis", s=9, alpha=0.6,
    )
    plt.title("Airline Passenger Groups: K-Means + PCA")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "passenger_clusters.png", dpi=160)
    plt.close()
    print("Saved models/passenger_clusters.png")
    print("K-Means created 4 groups. PCA explained variance:",
          round(float(pca.explained_variance_ratio_.sum()), 4))

    # Step 3B/C: Boosting model with five-fold CV and hyperparameter tuning.
    print("\n--- BOOSTING: XGBOOST + 5-FOLD CV + HYPERPARAMETER TUNING ---")
    xgb_pipeline = Pipeline([
        ("preprocessing", make_preprocessor(numeric_columns, categorical_columns)),
        ("classifier", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    parameter_options = {
        "classifier__n_estimators": [100, 150, 200],
        "classifier__max_depth": [3, 4, 5],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__subsample": [0.8, 1.0],
        "classifier__colsample_bytree": [0.8, 1.0],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=xgb_pipeline,
        param_distributions=parameter_options,
        n_iter=4,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    final_predictions = best_model.predict(X_test)
    xgb_result = {
        "Model": "Optimized XGBoost",
        "Accuracy": accuracy_score(y_test, final_predictions),
        "F1 Score": f1_score(y_test, final_predictions),
        "Recall": recall_score(y_test, final_predictions),
    }
    results.append(xgb_result)

    print("\nBest XGBoost parameters:", search.best_params_)
    print(f"Best 5-fold CV F1 score: {search.best_score_:.4f}")
    print(
        f"Test results: Accuracy={xgb_result['Accuracy']:.4f}, "
        f"F1={xgb_result['F1 Score']:.4f}, "
        f"Recall={xgb_result['Recall']:.4f}"
    )

    # Save trained model and outputs.
    joblib.dump(best_model, MODEL_DIR / "airline_model.pkl")
    comparison = pd.DataFrame(results).sort_values("F1 Score", ascending=False)
    comparison.to_csv(MODEL_DIR / "model_comparison.csv", index=False)

    with open(MODEL_DIR / "training_summary.json", "w", encoding="utf-8") as file:
        json.dump({
            "best_parameters": search.best_params_,
            "best_cv_f1": float(search.best_score_),
            "test_metrics": xgb_result,
            "training_rows": int(len(X_train)),
            "testing_rows": int(len(X_test)),
            "feature_count": int(X.shape[1]),
        }, file, indent=4)

    print("\n--- MODEL COMPARISON ---")
    print(comparison.to_string(index=False))
    print("\nSaved files:")
    print("  models/airline_model.pkl")
    print("  models/model_comparison.csv")
    print("  models/passenger_clusters.png")
    print("  models/training_summary.json")
    print("  feature_metadata.json")
    print("\nTRAINING COMPLETED SUCCESSFULLY.")

if __name__ == "__main__":
    main()
