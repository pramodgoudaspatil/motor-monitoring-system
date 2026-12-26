import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os
from supabase import create_client
from streamlit_autorefresh import st_autorefresh

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ---------------------------------------------------------
# Page setup and files
# ---------------------------------------------------------
st.set_page_config(
    page_title="Smart Motor Monitoring & AI Fault Detection",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Smart Motor Monitoring & AI Fault Detection")
st.caption("Sensor monitoring, AI fault prediction and model evaluation")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "updated_motor_sensor_readings_v4.csv")
MODEL_PATH = os.path.join(BASE_DIR, "motor_fault_detection_extra_trees.pkl")
ABNORMAL_THRESHOLD = 0.35
TEMP_LIMIT = 35.0
VIBRATION_LIMIT = 1.0
CURRENT_LIMIT = 1.0

@st.cache_resource
def get_supabase():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        return None
    return create_client(url, key)

supabase = get_supabase()

def get_live_readings(limit=500):
    if supabase is None:
        return pd.DataFrame()
    try:
        result = (supabase.table("motor_readings").select("*")
                  .order("created_at", desc=True).limit(limit).execute())
        rows = result.data or []
        if not rows:
            return pd.DataFrame()
        live = pd.DataFrame(rows)
        if "payload" in live.columns:
            payload = pd.json_normalize(live["payload"])
            live = pd.concat([live.drop(columns=["payload"]), payload], axis=1)
        return live.sort_values("created_at")
    except Exception as exc:
        st.warning(f"Could not retrieve live readings: {exc}")
        return pd.DataFrame()

live_df = get_live_readings()

# Features used by the trained Extra Trees pipeline (10 sensor features)
FEATURES = [
    "Ax_g", "Ay_g", "Az_g",
    "Gx_deg_s", "Gy_deg_s", "Gz_deg_s",
    "vibration_g", "temperature_C", "current_A", "RPM"
]

@st.cache_data
def load_dataset(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model(path):
    return joblib.load(path)

try:
    df = load_dataset(DATA_PATH)
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error("Could not load the dataset or saved model.")
    st.code(f"Dataset expected at: {DATA_PATH}\nModel expected at: {MODEL_PATH}")
    st.exception(e)
    st.stop()

missing_columns = [c for c in FEATURES + ["label"] if c not in df.columns]
if missing_columns:
    st.error(f"Required columns missing from CSV: {missing_columns}")
    st.stop()

# Live refresh (updates the dashboard every second while open)
st_autorefresh(interval=1000, key="motor_live_refresh")

# ---------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------
page = st.sidebar.radio(
    "Dashboard Navigation",
    [
        "Overview",
        "Sensor Monitoring",
        "AI Fault Prediction",
        "Dataset",
        "AI Model Performance",
        "AI Algorithm Comparison"
    ]
)

# ---------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------
if page == "Overview":
    st.header("Motor Monitoring Overview")

    display_df = pd.concat([df, live_df], ignore_index=True, sort=False) if not live_df.empty else df
    total = len(display_df)
    labels = pd.to_numeric(display_df.get("label", pd.Series(dtype=float)), errors="coerce")
    normal = int((labels == 0).sum())
    abnormal = int((labels == 1).sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Readings", total)
    c2.metric("Normal Readings", normal)
    c3.metric("Abnormal Readings", abnormal)

    st.subheader("Motor Sensor Readings")
    sensor_options = [
        "vibration_g", "temperature_C", "current_A", "RPM",
        "Ax_g", "Ay_g", "Az_g", "Gx_deg_s", "Gy_deg_s", "Gz_deg_s"
    ]
    sensor = st.selectbox("Select Sensor", sensor_options)
    chart_df = display_df[[sensor]].dropna().tail(300).reset_index().rename(columns={"index": "Reading"})
    st.plotly_chart(
        px.line(chart_df, x="Reading", y=sensor, title=f"{sensor} Readings"),
        use_container_width=True
    )

    if not live_df.empty:
        st.success(f"Live receiver connected — showing {len(live_df)} recent saved readings. Auto-refresh: 1 second.")
        st.dataframe(live_df.tail(10), use_container_width=True)
    else:
        st.info("No live readings received yet. Check the receiver URL and Supabase connection. Historical dataset remains available.")

# ---------------------------------------------------------
# 2. Sensor Monitoring
# ---------------------------------------------------------
elif page == "Sensor Monitoring":
    st.header("Sensor Monitoring")

    sensor_titles = [
        ("vibration_g", "Vibration Monitoring"),
        ("temperature_C", "Temperature Monitoring"),
        ("current_A", "Current Monitoring"),
        ("RPM", "RPM Monitoring")
    ]

    display_df = pd.concat([df, live_df], ignore_index=True, sort=False) if not live_df.empty else df
    for col, title in sensor_titles:
        st.subheader(title)
        plot_df = display_df[[col]].dropna().tail(300).reset_index().rename(columns={"index": "Reading"})
        st.plotly_chart(
            px.line(plot_df, x="Reading", y=col, title=title),
            use_container_width=True
        )

# ---------------------------------------------------------
# 3. AI Fault Prediction
# ---------------------------------------------------------
elif page == "AI Fault Prediction":
    st.header("AI Motor Fault Prediction")
    st.write("Enter the 10 sensor readings, then select Predict Motor Condition.")
    st.info("Prediction model: Extra Trees. Missing temperature values are handled by the model pipeline.")

    defaults = {}
    for feature in FEATURES:
        series = pd.to_numeric(df[feature], errors="coerce").dropna()
        defaults[feature] = float(series.median()) if not series.empty else 0.0

    input_values = {}
    left, right = st.columns(2)
    for i, feature in enumerate(FEATURES):
        target = left if i % 2 == 0 else right
        input_values[feature] = target.number_input(
            feature,
            value=defaults[feature],
            format="%.4f",
            key=f"prediction_{feature}"
        )

    if st.button("Predict Motor Condition", type="primary"):
        input_df = pd.DataFrame([input_values], columns=FEATURES)
        try:
            probabilities = model.predict_proba(input_df)[0]
            class_to_prob = {int(cls): float(prob) for cls, prob in zip(model.classes_, probabilities)}
            abnormal_probability = class_to_prob.get(1, 0.0)
            normal_probability = class_to_prob.get(0, 0.0)
            is_abnormal = abnormal_probability >= ABNORMAL_THRESHOLD
            if is_abnormal:
                st.error("Prediction: ABNORMAL MOTOR CONDITION")
            else:
                st.success("Prediction: NORMAL MOTOR CONDITION")
            st.write(f"Normal probability: {normal_probability:.1%}")
            st.write(f"Abnormal probability: {abnormal_probability:.1%}")
            st.caption("Abnormal decision threshold: 35%")
            reasons = []
            if input_values["temperature_C"] > TEMP_LIMIT:
                reasons.append(f"Temperature is above {TEMP_LIMIT:.0f} °C.")
            if input_values["vibration_g"] > VIBRATION_LIMIT:
                reasons.append(f"Vibration is above {VIBRATION_LIMIT:.1f} g.")
            if input_values["current_A"] > CURRENT_LIMIT:
                reasons.append(f"Current is above {CURRENT_LIMIT:.1f} A.")
            if input_values["RPM"] <= 0:
                reasons.append("RPM is zero or motor rotation is not detected.")
            if is_abnormal:
                st.subheader("Possible abnormal-condition indicators")
                if reasons:
                    for reason in reasons:
                        st.write("• " + reason)
                else:
                    st.write("The AI model detected an abnormal pattern across the sensor inputs. No individual threshold was exceeded.")
            else:
                st.info("No configured sensor-rule indicators were detected.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    st.warning(
        "This is an experimental model trained on a small dataset. "
        "Do not use its prediction as the only safety mechanism for a real motor."
    )

# ---------------------------------------------------------
# 4. Dataset
# ---------------------------------------------------------
elif page == "Dataset":
    st.header("Motor Sensor Dataset")
    st.write(f"Dataset shape: {df.shape}")
    combined_df = pd.concat([df, live_df], ignore_index=True, sort=False) if not live_df.empty else df
    st.dataframe(combined_df, use_container_width=True)

    csv_data = combined_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Dataset CSV",
        data=csv_data,
        file_name="motor_sensor_dataset.csv",
        mime="text/csv"
    )

# ---------------------------------------------------------
# 5. AI Model Performance (current saved model)
# ---------------------------------------------------------
elif page == "AI Model Performance":
    st.header("AI Model Performance")
    st.caption("5-fold stratified cross-validation of the deployed Extra Trees pipeline on labelled records")

    valid_df = df[FEATURES + ["label"]].copy()
    for col in FEATURES:
        valid_df[col] = pd.to_numeric(valid_df[col], errors="coerce")
    valid_df = valid_df.dropna(subset=["label"])

    X = valid_df[FEATURES]
    y = valid_df["label"].astype(int)

    if y.nunique() < 2 or y.value_counts().min() < 5:
        st.error("Not enough examples in each class for 5-fold stratified cross-validation.")
    else:
        @st.cache_data
        def calculate_current_model_metrics(_model, X_data, y_data):
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            predictions = cross_val_predict(clone(_model), X_data, y_data, cv=cv)
            return (
                accuracy_score(y_data, predictions),
                precision_score(y_data, predictions, zero_division=0),
                recall_score(y_data, predictions, zero_division=0),
                f1_score(y_data, predictions, zero_division=0),
                confusion_matrix(y_data, predictions, labels=[0, 1]),
                classification_report(
                    y_data, predictions, labels=[0, 1],
                    target_names=["Normal", "Abnormal"],
                    output_dict=True, zero_division=0
                )
            )

        try:
            accuracy, precision, recall, f1, cm, report = calculate_current_model_metrics(
                model, X, y
            )
            a, p, r, f = st.columns(4)
            a.metric("Accuracy", f"{accuracy:.2%}")
            p.metric("Precision", f"{precision:.2%}")
            r.metric("Recall", f"{recall:.2%}")
            f.metric("F1 Score", f"{f1:.2%}")

            st.subheader("Confusion Matrix")
            cm_df = pd.DataFrame(
                cm,
                index=["Actual Normal", "Actual Abnormal"],
                columns=["Predicted Normal", "Predicted Abnormal"]
            )
            st.plotly_chart(
                px.imshow(
                    cm_df, text_auto=True, aspect="auto",
                    title="5-Fold Cross-Validated Confusion Matrix",
                    labels=dict(x="Predicted Class", y="Actual Class", color="Records")
                ),
                use_container_width=True
            )

            st.subheader("Classification Report")
            report_df = pd.DataFrame(report).T
            st.dataframe(report_df.round(3), use_container_width=True)

            classifier = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
            if hasattr(classifier, "feature_importances_"):
                st.subheader("Extra Trees Feature Importance")
                importance_df = pd.DataFrame({
                    "Feature": FEATURES,
                    "Importance": classifier.feature_importances_
                }).sort_values("Importance", ascending=True)
                st.plotly_chart(
                    px.bar(
                        importance_df, x="Importance", y="Feature",
                        orientation="h", title="Extra Trees Feature Importance"
                    ),
                    use_container_width=True
                )

            st.caption(
                f"Evaluation used {len(valid_df)} labelled rows. "
                "Missing sensor values are imputed inside each cross-validation fold."
            )
        except Exception as e:
            st.error(f"Could not calculate model performance: {e}")

# ---------------------------------------------------------
# 6. AI Algorithm Comparison
# ---------------------------------------------------------
elif page == "AI Algorithm Comparison":
    st.header("AI Algorithm Comparison")
    st.write(
        "Comparison of the cross-validation results calculated for the motor fault dataset."
    )

    comparison = pd.DataFrame([
        {
            "Algorithm": "Extra Trees",
            "Accuracy (%)": 65.24,
            "Precision (%)": 68.95,
            "Recall (%)": 74.70,
            "F1 Score (%)": 71.42,
            "Balanced Accuracy (%)": 63.32
        },
        {
            "Algorithm": "Random Forest",
            "Accuracy (%)": 65.43,
            "Precision (%)": 69.53,
            "Recall (%)": 74.85,
            "F1 Score (%)": 71.33,
            "Balanced Accuracy (%)": 63.81
        },
        {
            "Algorithm": "SVM",
            "Accuracy (%)": 69.24,
            "Precision (%)": 86.06,
            "Recall (%)": 56.36,
            "F1 Score (%)": 67.06,
            "Balanced Accuracy (%)": 72.21
        },
        {
            "Algorithm": "KNN",
            "Accuracy (%)": 63.33,
            "Precision (%)": 70.74,
            "Recall (%)": 61.36,
            "F1 Score (%)": 64.69,
            "Balanced Accuracy (%)": 63.88
        },
        {
            "Algorithm": "Logistic Regression",
            "Accuracy (%)": 64.33,
            "Precision (%)": 77.06,
            "Recall (%)": 54.70,
            "F1 Score (%)": 62.52,
            "Balanced Accuracy (%)": 66.52
        }
    ])

    st.subheader("Performance Results")
    st.dataframe(
        comparison.sort_values("F1 Score (%)", ascending=False).reset_index(drop=True),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Algorithm F1 Score Comparison")
    f1_chart = comparison.sort_values("F1 Score (%)", ascending=True)
    st.plotly_chart(
        px.bar(
            f1_chart, x="F1 Score (%)", y="Algorithm",
            orientation="h", text="F1 Score (%)",
            title="F1 Score of Actual Machine-Learning Algorithms"
        ),
        use_container_width=True
    )

    st.subheader("Accuracy and Balanced Accuracy")
    score_long = comparison.melt(
        id_vars="Algorithm",
        value_vars=["Accuracy (%)", "Balanced Accuracy (%)"],
        var_name="Metric",
        value_name="Score (%)"
    )
    st.plotly_chart(
        px.bar(
            score_long, x="Algorithm", y="Score (%)", color="Metric",
            barmode="group", title="Accuracy vs Balanced Accuracy"
        ),
        use_container_width=True
    )

    st.success(
        "Earlier algorithm benchmark: Extra Trees recorded the highest F1 score (71.42%). "
        "The newly trained deployed Extra Trees model is evaluated separately on the AI Model Performance page."
    )
    st.write(
        "**Earlier benchmark interpretation:** Extra Trees had the highest F1 score (71.42%) "
        "and 74.70% recall. Random Forest was very close, with 74.85% recall. "
        "SVM had the highest accuracy (69.24%) and balanced accuracy (72.21%). "
        "These are earlier benchmark results, not the latest deployed-model evaluation."
    )

    st.warning(
        "Dummy Baseline is intentionally excluded from the model ranking because "
        "it is a reference baseline, not a useful fault-learning model. Its 100% "
        "recall with 58.43% accuracy indicates that it predicts the majority class "
        "rather than learning sensor-based fault patterns."
    )

    st.info(
        "The AI Fault Prediction page now uses the newly trained Extra Trees pipeline "
        f"loaded from `{MODEL_PATH}`. The earlier algorithm benchmark above is retained "
        "as a separate comparison; the deployed model results appear on AI Model Performance."
    )
