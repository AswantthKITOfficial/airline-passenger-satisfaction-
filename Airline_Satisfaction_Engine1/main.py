
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score
)
from sklearn.model_selection import RandomizedSearchCV

from xgboost import XGBClassifier

# Create model folder
os.makedirs("models", exist_ok=True)

# 1. LOAD DATASET
df = pd.read_csv(
    "dataset/airline_passenger_satisfaction.csv"
)

print("Dataset loaded successfully!")
print(df.head())
print(df.info())

# Remove unnecessary columns
df.drop(
    columns=["Unnamed: 0", "id"],
    errors="ignore",
    inplace=True
)

# Remove rows without target values
df.dropna(subset=["satisfaction"], inplace=True)

# Convert target into numbers
df["satisfaction"] = (
    df["satisfaction"].str.strip().map({
        "satisfied": 1,
        "neutral or dissatisfied": 0
    })
)

df.dropna(subset=["satisfaction"], inplace=True)

# Separate input and output
X = df.drop("satisfaction", axis=1)
y = df["satisfaction"].astype(int)

# Identify numerical and categorical columns
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

# 2. DATA PREPROCESSING

numeric_process = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_process = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_process, num_cols),
    ("cat", categorical_process, cat_cols)
], sparse_threshold=0)

# 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 3. BASELINE MODELS

models = {
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    )
}

results = []

for name, algorithm in models.items():

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    recall = recall_score(y_test, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "F1 Score": f1,
        "Recall": recall
    })

    print("\n", name)
    print("Accuracy:", accuracy)
    print("F1 Score:", f1)
    print("Recall:", recall)

# 4. UNSUPERVISED LEARNING - K MEANS

cluster_preprocessor = ColumnTransformer([
    ("num", numeric_process, num_cols),
    ("cat", categorical_process, cat_cols)
], sparse_threshold=0)

sample_size = min(10000, len(X_train))
sample = X_train.sample(
    n=sample_size,
    random_state=42
)

cluster_data = cluster_preprocessor.fit_transform(sample)

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(cluster_data)

print("\nK-Means Clustering completed!")
print("Number of passenger groups:", len(set(clusters)))

# PCA for visualization
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(cluster_data)

plt.figure(figsize=(8, 5))
plt.scatter(
    reduced_data[:, 0],
    reduced_data[:, 1],
    c=clusters,
    cmap="viridis",
    alpha=0.6
)

plt.title("Airline Passenger Segmentation using K-Means and PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.savefig("models/passenger_clusters.png")
plt.show()

# 5. BOOSTING - XGBOOST

xgb_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])

parameters = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [3, 5],
    "classifier__learning_rate": [0.05, 0.1]
}

search = RandomizedSearchCV(
    xgb_pipeline,
    parameters,
    n_iter=5,
    cv=5,
    scoring="f1",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nStarting 5-Fold Cross Validation...")

search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\nBest Parameters:", search.best_params_)
print("Best CV F1 Score:", search.best_score_)

# Evaluate optimized model
final_predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, final_predictions)
f1 = f1_score(y_test, final_predictions)
recall = recall_score(y_test, final_predictions)

results.append({
    "Model": "Optimized XGBoost",
    "Accuracy": accuracy,
    "F1 Score": f1,
    "Recall": recall
})

# 6. MODEL COMPARISON

comparison = pd.DataFrame(results)

print("\nFINAL MODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv("models/model_comparison.csv", index=False)

# 7. SAVE BEST MODEL

joblib.dump(best_model, "models/airline_model.pkl")

# Save default values for remaining UI inputs
defaults = {}

for col in num_cols:
    defaults[col] = float(X_train[col].median())

for col in cat_cols:
    defaults[col] = str(X_train[col].mode().iloc[0])

with open("defaults.json", "w") as file:
    json.dump(defaults, file)

print("\nModel saved successfully!")
print("Project training completed!")
