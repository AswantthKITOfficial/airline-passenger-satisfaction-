"""
Airline Satisfaction Engine - Streamlit application
Run after training: python -m streamlit run app.py
"""

from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "airline_model.pkl"
METADATA_PATH = ROOT / "feature_metadata.json"
COMPARISON_PATH = ROOT / "models" / "model_comparison.csv"
CLUSTER_IMAGE = ROOT / "models" / "passenger_clusters.png"

st.set_page_config(
    page_title="Airline Satisfaction Engine",
    page_icon="✈️",
    layout="wide",
)

st.title("✈️ Airline Satisfaction Engine")
st.write(
    "Predict whether an airline passenger is likely to be satisfied "
    "using a machine-learning model trained on the supplied dataset."
)

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("The trained model files are not available yet.")
    st.info(
        "First open the VS Code terminal in this project folder and run: "
        "`python main.py`. Wait until it prints TRAINING COMPLETED SUCCESSFULLY. "
        "Then run: `python -m streamlit run app.py`."
    )
    st.stop()

@st.cache_resource
def load_model(path):
    return joblib.load(path)

model = load_model(str(MODEL_PATH))
with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

st.subheader("Passenger details")
st.caption(
    "Complete the passenger information below. All model input features "
    "are included so the prediction is based on the values you enter."
)

values = {}
features = metadata["features"]

# Divide the inputs into two columns to keep the form readable.
with st.form("passenger_prediction_form"):
    left, right = st.columns(2)
    for index, feature in enumerate(features):
        container = left if index % 2 == 0 else right
        name = feature["name"]
        with container:
            if feature["type"] == "categorical":
                options = feature["options"]
                default = feature["default"]
                default_index = options.index(default) if default in options else 0
                values[name] = st.selectbox(
                    name.replace("_", " ").title(),
                    options=options,
                    index=default_index,
                )
            else:
                minimum = feature["minimum"]
                maximum = feature["maximum"]
                default = feature["default"]
                step = feature.get("step", 1.0)
                # Streamlit number_input requires a non-empty numeric range.
                if minimum == maximum:
                    values[name] = st.number_input(
                        name.replace("_", " ").title(),
                        value=float(default),
                        disabled=True,
                    )
                else:
                    values[name] = st.number_input(
                        name.replace("_", " ").title(),
                        min_value=float(minimum),
                        max_value=float(maximum),
                        value=float(default),
                        step=float(step),
                    )

    submitted = st.form_submit_button(
        "Predict Passenger Satisfaction",
        type="primary",
        use_container_width=True,
    )

if submitted:
    input_frame = pd.DataFrame([values], columns=[f["name"] for f in features])
    prediction = int(model.predict(input_frame)[0])
    probabilities = model.predict_proba(input_frame)[0]
    satisfied_probability = float(probabilities[1])

    st.divider()
    st.subheader("Prediction result")
    if prediction == 1:
        st.success("The model predicts: SATISFIED")
    else:
        st.warning("The model predicts: NEUTRAL OR DISSATISFIED")

    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric(
        "Probability of satisfied",
        f"{satisfied_probability * 100:.1f}%",
    )
    metric_col2.metric(
        "Probability of neutral/dissatisfied",
        f"{(1 - satisfied_probability) * 100:.1f}%",
    )
    st.progress(satisfied_probability)

st.divider()
tab1, tab2, tab3 = st.tabs(["Model comparison", "Passenger clusters", "About"])

with tab1:
    st.subheader("Baseline and optimized model results")
    if COMPARISON_PATH.exists():
        results = pd.read_csv(COMPARISON_PATH)
        st.dataframe(
            results.style.format({
                "Accuracy": "{:.3f}",
                "F1 Score": "{:.3f}",
                "Recall": "{:.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.bar_chart(results.set_index("Model")[["Accuracy", "F1 Score", "Recall"]])
    else:
        st.info("Run main.py to generate the model comparison.")

with tab2:
    st.subheader("K-Means passenger groups visualized with PCA")
    if CLUSTER_IMAGE.exists():
        st.image(str(CLUSTER_IMAGE), use_container_width=True)
    else:
        st.info("Run main.py to generate the passenger cluster chart.")

with tab3:
    st.markdown("""
    **Project workflow**
    1. Data preparation: missing-value imputation, categorical encoding,
       numerical scaling and an 80/20 train-test split.
    2. Baseline supervised models: Naive Bayes and Decision Tree.
    3. Unsupervised learning: K-Means clustering and PCA visualization.
    4. Optimization: XGBoost boosting, five-fold cross-validation and
       randomized hyperparameter search.
    5. Deployment: the trained pipeline is saved with Joblib and used here
       for live predictions.

    Predictions are estimates from the trained dataset model, not guarantees
    about an individual passenger's actual satisfaction.
    """)
