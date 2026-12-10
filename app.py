import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------- PAGE SETTINGS ---------------------------
st.set_page_config(
    page_title="Campus Placement Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_FILE = Path(__file__).parent / "Placement_Data_Full_Class.csv"

st.markdown(
    """
    <style>
    .stApp { background: #F4F8FA; color: #172B3A; }
    [data-testid="stSidebar"] { background: #102F3B; }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    .main-title { color: #103B49; font-size: 2.15rem; font-weight: 800; margin-bottom: 0.15rem; }
    .sub-title { color: #58717C; font-size: 1rem; margin-bottom: 1.2rem; }
    div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #DCE7EB;
        padding: 15px; border-radius: 12px;
    }
    div.stButton > button {
        background: #087F8C; color: white; border: 0;
        border-radius: 9px; font-weight: 650; min-height: 2.7rem;
    }
    div.stButton > button:hover { background: #066B76; color: white; }
    div[data-testid="stForm"] {
        background: white; padding: 18px; border-radius: 12px;
        border: 1px solid #DCE7EB;
    }
    h1, h2, h3 { color: #103B49; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------- DATA LOADING ---------------------------
@st.cache_data
def load_data(file_path: str, modified_time: float, file_size: int) -> pd.DataFrame:
    data = pd.read_csv(file_path)
    data.columns = data.columns.str.strip()
    return data


def find_column(data: pd.DataFrame, candidates):
    """Find a dataset column without depending on capitalization or spaces."""
    normalized = {str(col).strip().lower(): col for col in data.columns}
    for candidate in candidates:
        key = candidate.strip().lower()
        if key in normalized:
            return normalized[key]
    return None


if not DATA_FILE.exists():
    st.error(
        "Dataset file not found. Keep Placement_Data_Full_Class.csv in the same "
        "folder as app.py."
    )
    st.stop()

try:
    df = load_data(str(DATA_FILE), DATA_FILE.stat().st_mtime, DATA_FILE.stat().st_size)
except Exception as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

target_col = find_column(df, ["status"])
if target_col is None:
    st.error("The dataset must contain a 'status' column.")
    st.stop()

# Map placement labels to 1 and non-placement labels to 0.
status_values = df[target_col].astype(str).str.strip().str.lower()
y = status_values.map(
    lambda value: 1 if value in ["placed", "1", "yes", "true"] else
    0 if value in ["not placed", "not_placed", "0", "no", "false"] else np.nan
)
valid_rows = y.notna()
df = df.loc[valid_rows].copy()
y = y.loc[valid_rows].astype(int)

# Only attributes that are available in the placement dataset are model inputs.
column_map = {
    "ssc_p": find_column(df, ["ssc_p"]),
    "ssc_b": find_column(df, ["ssc_b"]),
    "hsc_p": find_column(df, ["hsc_p"]),
    "hsc_b": find_column(df, ["hsc_b"]),
    "hsc_s": find_column(df, ["hsc_s"]),
    "degree_p": find_column(df, ["degree_p"]),
    "degree_t": find_column(df, ["degree_t"]),
    "workex": find_column(df, ["workex"]),
    "etest_p": find_column(df, ["etest_p"]),
    "specialisation": find_column(df, ["specialisation"]),
    "mba_p": find_column(df, ["mba_p"]),
}
feature_cols = [col for col in column_map.values() if col is not None]

if not feature_cols:
    st.error("No supported placement attributes were found in the dataset.")
    st.stop()

X = df[feature_cols].copy()

# Force known numeric fields to numeric values.
numeric_keys = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]
numeric_cols = [column_map[key] for key in numeric_keys if column_map[key] is not None]
categorical_cols = [col for col in feature_cols if col not in numeric_cols]

for col in numeric_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# Remove rows with missing target only; imputers handle missing feature values.
if y.nunique() < 2:
    st.error("The dataset needs both Placed and Not Placed records to train the models.")
    st.stop()


# --------------------------- MODEL TRAINING ---------------------------
@st.cache_resource
def train_models(data_signature: str, X_data: pd.DataFrame, y_data: pd.Series):
    numeric_features = [col for col in X_data.columns if col in numeric_cols]
    categorical_features = [col for col in X_data.columns if col not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X_data,
        y_data,
        test_size=0.20,
        random_state=42,
        stratify=y_data,
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            min_samples_leaf=2,
        ),
    }

    trained = {}
    results = {}
    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        results[name] = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
            "Confusion matrix": confusion_matrix(y_test, predictions),
        }
        trained[name] = pipeline

    return trained, results, X_test, y_test


signature = hashlib.md5(
    (str(DATA_FILE.stat().st_mtime) + str(DATA_FILE.stat().st_size)).encode()
).hexdigest()

try:
    models, metrics, X_test, y_test = train_models(signature, X, y)
except Exception as exc:
    st.error(f"Model training failed: {exc}")
    st.stop()


# --------------------------- SIDEBAR ---------------------------
st.sidebar.markdown("## 🎓 Campus Placement")
st.sidebar.caption("Student placement prediction")
page = st.sidebar.radio(
    "Navigate",
    [
        "Dashboard",
        "Model Comparison",
        "Placement Predictor",
        "Feature Importance",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption("Machine-learning placement prediction demo")


# --------------------------- HEADER ---------------------------
st.markdown('<div class="main-title">Campus Placement Prediction System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Explore placement patterns and predict a student’s placement outcome.</div>',
    unsafe_allow_html=True,
)


# --------------------------- DASHBOARD ---------------------------
if page == "Dashboard":
    total_students = len(df)
    placed_count = int((y == 1).sum())
    not_placed_count = int((y == 0).sum())
    placement_rate = (placed_count / total_students * 100) if total_students else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total students", f"{total_students:,}")
    c2.metric("Placed", f"{placed_count:,}")
    c3.metric("Not placed", f"{not_placed_count:,}")
    c4.metric("Placement rate", f"{placement_rate:.1f}%")

    st.subheader("Placement Overview")
    left, right = st.columns(2)
    with left:
        counts = pd.Series(
            {"Placed": placed_count, "Not Placed": not_placed_count}
        )
        fig, ax = plt.subplots(figsize=(5, 3.5))
        counts.plot(kind="bar", ax=ax, color=["#0B9A8A", "#F29E4C"], rot=0)
        ax.set_ylabel("Number of students")
        ax.set_xlabel("")
        ax.set_title("Placement Status")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with right:
        display_cols = [col for col in [column_map["ssc_p"], column_map["hsc_p"], column_map["degree_p"], column_map["etest_p"], column_map["mba_p"]] if col]
        if display_cols:
            averages = X[display_cols].mean(numeric_only=True)
            averages.index = [str(name).replace("_", " ").upper() for name in averages.index]
            fig, ax = plt.subplots(figsize=(5, 3.5))
            averages.plot(kind="bar", ax=ax, color="#168C9A", rot=25)
            ax.set_ylabel("Average percentage")
            ax.set_title("Average Academic / Test Scores")
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.info("Academic score columns are not available in this dataset.")

    st.subheader("Student Data Preview")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)
    st.caption("The model uses academic scores, degree stream, work experience and specialisation. Gender and salary are not used as prediction inputs.")


# --------------------------- MODEL COMPARISON ---------------------------
elif page == "Model Comparison":
    st.subheader("Compare Prediction Models")
    metric_table = pd.DataFrame(metrics).T
    metric_table = metric_table[["Accuracy", "Precision", "Recall", "F1-score"]]
    st.dataframe(
        metric_table.style.format("{:.3f}").highlight_max(axis=0, color="#D5F2EC"),
        use_container_width=True,
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    metric_table.plot(kind="bar", ax=ax, color=["#087F8C", "#F29E4C", "#4C78A8", "#59A14F"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_title("Model Performance")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    selected_model = st.selectbox("View confusion matrix for", list(models.keys()))
    cm = metrics[selected_model]["Confusion matrix"]
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    image = ax.imshow(cm, cmap="GnBu")
    ax.set_xticks([0, 1], ["Not Placed", "Placed"])
    ax.set_yticks([0, 1], ["Not Placed", "Placed"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{selected_model} — Confusion Matrix")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=12)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("Scores are measured on a held-out test split. Results may vary with different data or training settings.")


# --------------------------- PLACEMENT PREDICTOR ---------------------------
elif page == "Placement Predictor":
    st.subheader("Enter Student Details")
    st.write("Fill in the student's academic and employability details to estimate the placement outcome.")

    def get_category_options(col, fallback):
        if col is None:
            return fallback
        values = sorted(df[col].dropna().astype(str).unique().tolist())
        return values if values else fallback

    def category_input(label, col, fallback, key):
        options = get_category_options(col, fallback)
        choice = st.selectbox(label, options + ["Other / enter custom value"], key=f"{key}_choice")
        if choice == "Other / enter custom value":
            return st.text_input(f"Enter {label.lower()}", key=f"{key}_custom").strip()
        return choice

    def number_input(label, default, key, min_value=0.0, max_value=100.0):
        return st.number_input(
            label,
            min_value=min_value,
            max_value=max_value,
            value=float(default),
            step=0.5,
            key=key,
        )

    with st.form("placement_prediction_form"):
        st.markdown("#### Academic Details")
        a1, a2 = st.columns(2)
        with a1:
            ssc_p = number_input("SSC Percentage", 70, "ssc_p")
            ssc_b = category_input("SSC Board", column_map["ssc_b"], ["Central", "Others"], "ssc_b")
            hsc_p = number_input("HSC Percentage", 70, "hsc_p")
            hsc_b = category_input("HSC Board", column_map["hsc_b"], ["Central", "Others"], "hsc_b")
            hsc_s = category_input("HSC Stream", column_map["hsc_s"], ["Science", "Commerce", "Arts"], "hsc_s")
        with a2:
            degree_p = number_input("Graduation Percentage", 70, "degree_p")
            degree_t = category_input(
                "Degree / Course",
                column_map["degree_t"],
                ["Sci&Tech", "Comm&Mgmt", "Others", "BSc Data Science", "BCA", "BTech", "BCom"],
                "degree_t",
            )
            workex = category_input("Work Experience", column_map["workex"], ["Yes", "No"], "workex")
            etest_p = number_input("Employability Test Score", 70, "etest_p")

        st.markdown("#### Specialisation Details")
        b1, b2 = st.columns(2)
        with b1:
            specialisation = category_input(
                "MBA Specialisation",
                column_map["specialisation"],
                ["Mkt&Fin", "Mkt&HR"],
                "specialisation",
            )
        with b2:
            mba_p = number_input("MBA Percentage", 70, "mba_p")

        submitted = st.form_submit_button("Predict Placement")

    if submitted:
        input_values = {}
        values_by_key = {
            "ssc_p": ssc_p,
            "ssc_b": ssc_b,
            "hsc_p": hsc_p,
            "hsc_b": hsc_b,
            "hsc_s": hsc_s,
            "degree_p": degree_p,
            "degree_t": degree_t,
            "workex": workex,
            "etest_p": etest_p,
            "specialisation": specialisation,
            "mba_p": mba_p,
        }
        for key, col in column_map.items():
            if col is not None:
                input_values[col] = values_by_key[key]

        input_df = pd.DataFrame([input_values], columns=feature_cols)
        model_choice = st.selectbox("Choose prediction model", list(models.keys()), key="prediction_model")
        chosen_model = models[model_choice]
        prediction = int(chosen_model.predict(input_df)[0])
        probabilities = chosen_model.predict_proba(input_df)[0]
        placed_probability = float(probabilities[list(chosen_model.classes_).index(1)]) * 100

        st.markdown("---")
        if prediction == 1:
            st.success("Prediction: Likely to be Placed")
        else:
            st.warning("Prediction: Likely Not to be Placed")

        r1, r2 = st.columns(2)
        r1.metric("Placement probability", f"{placed_probability:.1f}%")
        r2.metric("Model selected", model_choice)

        st.progress(int(round(placed_probability)))
        st.caption(
            "This is an educational prediction based on patterns in the supplied dataset, "
            "not a guarantee of an individual student's employment outcome."
        )
        if degree_t and column_map["degree_t"] is not None:
            known_degrees = set(df[column_map["degree_t"]].dropna().astype(str).str.lower())
            if degree_t.lower() not in known_degrees:
                st.info(
                    "This degree/course name was not present in the training data. "
                    "The app accepts it, but the model has not learned a degree-specific "
                    "placement pattern for this unseen value."
                )


# --------------------------- FEATURE IMPORTANCE ---------------------------
elif page == "Feature Importance":
    st.subheader("What Influences Placement Predictions?")
    st.write("This view estimates how much each input feature contributes to the model's predictions.")

    selected_model = st.selectbox("Choose model", list(models.keys()))
    with st.spinner("Calculating feature importance..."):
        try:
            importance = permutation_importance(
                models[selected_model],
                X_test,
                y_test,
                n_repeats=8,
                random_state=42,
                scoring="f1",
            )
            importance_df = pd.DataFrame(
                {
                    "Feature": X_test.columns,
                    "Importance": importance.importances_mean,
                }
            ).sort_values("Importance", ascending=True)

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(importance_df["Feature"], importance_df["Importance"], color="#0B8F91")
            ax.set_xlabel("Decrease in F1-score when feature is shuffled")
            ax.set_title(f"{selected_model} — Feature Importance")
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.dataframe(
                importance_df.sort_values("Importance", ascending=False).reset_index(drop=True),
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:
            st.error(f"Could not calculate feature importance: {exc}")

    st.caption("Feature importance describes model behaviour on this dataset; it does not prove that a feature causes placement.")
