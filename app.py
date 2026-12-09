import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.inspection import permutation_importance

st.set_page_config(page_title="Campus Placement Predictor", page_icon="🎓", layout="wide")

st.title("🎓 Campus Placement Prediction System")
st.write("Predicts campus placement outcomes using academic and employability indicators.")
st.caption("Educational demonstration only. Predictions are not guarantees of an individual's employment outcome.")

DATA_FILE = "Placement_Data_Full_Class.csv"

FEATURES = [
    "ssc_p", "ssc_b", "hsc_p", "hsc_b", "hsc_s",
    "degree_p", "degree_t", "workex", "etest_p",
    "specialisation", "mba_p"
]
NUMERIC = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]
CATEGORICAL = ["ssc_b", "hsc_b", "hsc_s", "degree_t", "workex", "specialisation"]

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    required = FEATURES + ["status"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    df = df[required].copy()
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    df = df[df["status"].isin(["placed", "not placed"])].copy()
    df["status"] = df["status"].map({"placed": 1, "not placed": 0})
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    df = df.drop_duplicates()
    return df

@st.cache_resource
def train_models():
    df = load_data()
    X = df[FEATURES]
    y = df["status"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline, CATEGORICAL)
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=3,
            class_weight="balanced", random_state=42
        )
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    trained = {}
    rows = []
    for name, classifier in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0)
        })
        trained[name] = pipeline

    return df, trained, pd.DataFrame(rows), X_test, y_test

try:
    df, models, results, X_test, y_test = train_models()
except Exception as exc:
    st.error(f"Could not load or train the model: {exc}")
    st.info("Make sure Placement_Data_Full_Class.csv is in the same folder as app.py.")
    st.stop()

st.subheader("Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Student records", len(df))
c2.metric("Placement records", int(df["status"].sum()))
c3.metric("Not placed", int((df["status"] == 0).sum()))

st.subheader("Model comparison")
display_results = results.copy()
for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
    display_results[col] = (display_results[col] * 100).round(2).astype(str) + "%"
st.dataframe(display_results, use_container_width=True, hide_index=True)
st.caption("Metrics are calculated on a held-out 20% test split. With only 215 records, results can vary across different splits.")

best_model_name = results.sort_values("F1 Score", ascending=False).iloc[0]["Model"]
st.write(f"**Highest test-set F1 score in this run:** {best_model_name}")

left, right = st.columns(2)
with left:
    st.subheader("Placement distribution")
    counts = df["status"].map({1: "Placed", 0: "Not Placed"}).value_counts()
    fig, ax = plt.subplots()
    ax.bar(counts.index, counts.values)
    ax.set_ylabel("Number of students")
    ax.set_title("Placement status")
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Confusion matrix")
    chosen_for_chart = st.selectbox("Choose model for confusion matrix", list(models.keys()), key="cm_model")
    pred_chart = models[chosen_for_chart].predict(X_test)
    cm = confusion_matrix(y_test, pred_chart, labels=[0, 1])
    fig2, ax2 = plt.subplots()
    ax2.imshow(cm)
    ax2.set_xticks([0, 1], labels=["Not Placed", "Placed"])
    ax2.set_yticks([0, 1], labels=["Not Placed", "Placed"])
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    ax2.set_title(chosen_for_chart)
    for (i, j), value in np.ndenumerate(cm):
        ax2.text(j, i, str(value), ha="center", va="center")
    st.pyplot(fig2)
    plt.close(fig2)

st.divider()
st.header("🔮 Predict a student's placement")
st.write("Enter student details below and select a trained model.")

with st.form("prediction_form"):
    a, b, c = st.columns(3)
    with a:
        ssc_p = st.number_input("10th percentage", min_value=0.0, max_value=100.0, value=75.0, step=0.5)
        hsc_p = st.number_input("12th percentage", min_value=0.0, max_value=100.0, value=75.0, step=0.5)
        degree_p = st.number_input("Degree percentage", min_value=0.0, max_value=100.0, value=70.0, step=0.5)
        etest_p = st.number_input("Employability test score", min_value=0.0, max_value=100.0, value=70.0, step=0.5)
    with b:
        ssc_b = st.selectbox("10th board", ["Central", "Others"])
        hsc_b = st.selectbox("12th board", ["Central", "Others"])
        hsc_s = st.selectbox("12th stream", ["Science", "Commerce", "Arts"])
        degree_t = st.selectbox("Degree stream", ["Sci&Tech", "Comm&Mgmt", "Others"])
    with c:
        workex = st.selectbox("Work experience", ["Yes", "No"])
        specialisation = st.selectbox("MBA specialization", ["Mkt&Fin", "Mkt&HR"])
        mba_p = st.number_input("MBA percentage", min_value=0.0, max_value=100.0, value=65.0, step=0.5)
        model_choice = st.selectbox("Prediction model", list(models.keys()))
    submitted = st.form_submit_button("Predict Placement", type="primary")

if submitted:
    student = pd.DataFrame([{
        "ssc_p": ssc_p, "ssc_b": ssc_b,
        "hsc_p": hsc_p, "hsc_b": hsc_b, "hsc_s": hsc_s,
        "degree_p": degree_p, "degree_t": degree_t,
        "workex": workex, "etest_p": etest_p,
        "specialisation": specialisation, "mba_p": mba_p
    }], columns=FEATURES)

    model = models[model_choice]
    prediction = int(model.predict(student)[0])
    probabilities = model.predict_proba(student)[0]
    placed_probability = float(probabilities[1]) * 100

    st.subheader("Prediction result")
    if prediction == 1:
        st.success("Prediction: PLACED")
    else:
        st.warning("Prediction: NOT PLACED")
    st.metric("Model-estimated placement probability", f"{placed_probability:.1f}%")
    st.progress(int(round(placed_probability)))
    st.caption("This probability is a model estimate based on a small historical dataset. It is not a guarantee or an individual assessment.")

with st.expander("View dataset sample"):
    st.dataframe(df.head(10), use_container_width=True)

st.caption("Project: Predicting Campus Placement Outcomes | Models: Logistic Regression and Random Forest")
