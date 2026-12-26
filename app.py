import os, json
from pathlib import Path
from datetime import datetime, timezone

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import requests

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None

st.set_page_config(page_title="Smart Motor Monitoring & AI Fault Detection", page_icon="⚙️", layout="wide")
st.title("⚙️ Smart Motor Monitoring & AI Fault Detection")
st.caption("Live ESP32 sensor monitoring, continuous Extra Trees fault prediction and model evaluation")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "updated_motor_sensor_readings_v4.csv"
MODEL_PATH = BASE_DIR / "motor_fault_detection_extra_trees.pkl"
ABNORMAL_THRESHOLD = 0.35
TEMP_LIMIT_C = 35.0
VIBRATION_LIMIT_G = 1.0
CURRENT_LIMIT_A = 1.0
RPM_MINIMUM = 1.0
MAX_POINTS = 60
FEATURES = ["Ax_g", "Ay_g", "Az_g", "Gx_deg_s", "Gy_deg_s", "Gz_deg_s", "vibration_g", "temperature_C", "current_A", "RPM"]
SENSOR_FIELDS = ["vibration_g", "temperature_C", "current_A", "RPM", "Ax_g", "Ay_g", "Az_g", "Gx_deg_s", "Gy_deg_s", "Gz_deg_s"]

@st.cache_resource
def load_model(path):
    return joblib.load(path)

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

@st.cache_data(ttl=1, show_spinner=False)
def fetch_live_rows(url, key):
    """Fetch recent Supabase records; each receiver insert stores ESP32 JSON in payload."""
    endpoint = url.rstrip("/") + "/rest/v1/motor_readings"
    headers = {"apikey": key, "Authorization": f"Bearer {key}", "Accept": "application/json"}
    params = {"select": "created_at,payload", "order": "created_at.desc", "limit": "500"}
    response = requests.get(endpoint, headers=headers, params=params, timeout=12)
    response.raise_for_status()
    records = response.json()
    rows = []
    for record in records:
        payload = record.get("payload") or {}
        if isinstance(payload, str):
            try: payload = json.loads(payload)
            except Exception: payload = {}
        if not isinstance(payload, dict): payload = {}
        row = dict(payload)
        row["timestamp"] = row.get("timestamp") or record.get("created_at")
        rows.append(row)
    return rows

def as_number(value):
    try:
        if value is None or value == "": return float("nan")
        return float(value)
    except (TypeError, ValueError):
        return float("nan")

def explain_sensor_indicators(values):
    reasons = []
    checks = [
        ("temperature_C", TEMP_LIMIT_C, "Temperature above 35 °C"),
        ("vibration_g", VIBRATION_LIMIT_G, "Vibration above 1.0 g"),
        ("current_A", CURRENT_LIMIT_A, "Current above 1.0 A"),
    ]
    for field, limit, message in checks:
        value = as_number(values.get(field))
        if pd.notna(value) and value > limit:
            reasons.append(f"{message} (measured {value:.3f}; limit {limit:g})")
    rpm = as_number(values.get("RPM"))
    if pd.notna(rpm) and rpm <= RPM_MINIMUM:
        reasons.append(f"Motor speed is zero or near zero (RPM {rpm:.1f})")
    return reasons

def predict_live(values, model):
    missing = [f for f in FEATURES if pd.isna(as_number(values.get(f)))]
    if missing:
        return None, None, None, ["Live data is missing required model inputs: " + ", ".join(missing)]
    sample = pd.DataFrame([{f: as_number(values.get(f)) for f in FEATURES}], columns=FEATURES)
    probabilities = model.predict_proba(sample)[0]
    class_probs = {int(c): float(p) for c, p in zip(model.classes_, probabilities)}
    p_normal = class_probs.get(0, 0.0)
    p_abnormal = class_probs.get(1, 0.0)
    status = 1 if p_abnormal >= ABNORMAL_THRESHOLD else 0
    reasons = explain_sensor_indicators(values) if status == 1 else []
    if status == 1 and not reasons:
        reasons = ["AI detected an abnormal sensor pattern; no configured individual sensor threshold was crossed. The model does not identify a physical cause."]
    return status, p_normal, p_abnormal, reasons

# Load the original historical dataset and the exact trained Extra Trees pipeline.
try:
    historical_df = load_csv(str(DATA_PATH))
    model = load_model(str(MODEL_PATH))
except Exception as exc:
    st.error("Could not load the historical CSV or trained Extra Trees model. Check that both files are in the GitHub repository root.")
    st.exception(exc)
    st.stop()

missing_cols = [c for c in FEATURES + ["label"] if c not in historical_df.columns]
if missing_cols:
    st.error(f"The historical CSV is missing required columns: {missing_cols}")
    st.stop()

# Credentials are stored in Streamlit Cloud Secrets, never in this source file.
try:
    SUPABASE_URL = st.secrets.get("SUPABASE_URL", os.getenv("SUPABASE_URL", ""))
    SUPABASE_KEY = st.secrets.get("SUPABASE_KEY", os.getenv("SUPABASE_KEY", ""))
except Exception:
    SUPABASE_URL = os.getenv("SUPABASE_URL", "")
    SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

live_rows, live_error = [], None
if SUPABASE_URL and SUPABASE_KEY:
    try:
        live_rows = fetch_live_rows(SUPABASE_URL, SUPABASE_KEY)
    except Exception as exc:
        live_error = str(exc)
else:
    live_error = "Supabase credentials are not configured in Streamlit Secrets."

live_df = pd.DataFrame(live_rows)
if not live_df.empty:
    for col in FEATURES + SENSOR_FIELDS:
        if col in live_df.columns:
            live_df[col] = pd.to_numeric(live_df[col], errors="coerce")
    if "timestamp" in live_df.columns:
        live_df["timestamp"] = pd.to_datetime(live_df["timestamp"], errors="coerce", utc=True)
    live_df = live_df.sort_values("timestamp", na_position="last").tail(MAX_POINTS).reset_index(drop=True)

# Add current reading and prediction to the top of the app for quick visibility.
latest = live_rows[0] if live_rows else None
if latest:
    latest_status, latest_normal_p, latest_abnormal_p, latest_reasons = predict_live(latest, model)
    st.caption("Live receiver: connected · Refresh interval: 1 second · Graph window: latest 60 readings")
    c1, c2, c3 = st.columns(3)
    c1.metric("Latest Temperature", f"{as_number(latest.get('temperature_C')):.2f} °C" if pd.notna(as_number(latest.get('temperature_C'))) else "—")
    c2.metric("Latest Current", f"{as_number(latest.get('current_A')):.3f} A" if pd.notna(as_number(latest.get('current_A'))) else "—")
    c3.metric("Latest RPM", f"{as_number(latest.get('RPM')):.1f}" if pd.notna(as_number(latest.get('RPM'))) else "—")
else:
    latest_status = latest_normal_p = latest_abnormal_p = None
    latest_reasons = []
    st.warning("No live sensor readings have been received yet. Historical data remains available below.")
    if live_error: st.caption(f"Live data connection detail: {live_error}")

# Navigation
page = st.sidebar.radio("Dashboard Navigation", ["Overview", "Sensor Monitoring", "AI Fault Prediction", "Dataset", "AI Model Performance", "AI Algorithm Comparison"])
st.sidebar.caption("Live data refreshes every second while this page is open.")

# Charts: chronological samples are plotted oldest-to-newest, so the newest sample is at the right edge;
# as each new sample arrives, the window advances and older samples leave from the left.
def plot_sensor(field, title):
    if not live_df.empty and field in live_df.columns:
        chart = live_df[["timestamp", field]].dropna().copy()
        if not chart.empty:
            fig = px.line(chart, x="timestamp", y=field, title=title, markers=False)
            fig.update_xaxes(title="Time", autorange=True)
            fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), xaxis=dict(autorange=True))
            st.plotly_chart(fig, use_container_width=True)
            return
    hist = historical_df[[field]].copy()
    hist[field] = pd.to_numeric(hist[field], errors="coerce")
    hist = hist.dropna().tail(MAX_POINTS).reset_index(drop=True)
    hist["Reading"] = range(len(hist))
    st.plotly_chart(px.line(hist, x="Reading", y=field, title=title), use_container_width=True)
    st.caption("Showing historical CSV readings until live values for this sensor are available.")

if page == "Overview":
    st.header("Motor Monitoring Overview")
    total = len(historical_df) + len(live_df)
    normal_count = int((pd.to_numeric(historical_df["label"], errors="coerce") == 0).sum())
    abnormal_count = int((pd.to_numeric(historical_df["label"], errors="coerce") == 1).sum())
    a, b, c = st.columns(3)
    a.metric("Historical Readings", len(historical_df))
    b.metric("Live Readings Available", len(live_df))
    c.metric("Historical Abnormal Labels", abnormal_count)
    sensor = st.selectbox("Select Sensor", SENSOR_FIELDS)
    plot_sensor(sensor, f"Live {sensor} trend (latest readings at right)")

elif page == "Sensor Monitoring":
    st.header("Live Sensor Monitoring")
    st.info("Each new sample is added at the right edge. The visible 60-reading window advances continuously, moving older samples off the left edge.")
    for field, title in [("vibration_g", "Vibration Monitoring"), ("temperature_C", "Temperature Monitoring"), ("current_A", "Current Monitoring"), ("RPM", "RPM Monitoring")]:
        st.subheader(title)
        plot_sensor(field, title)
    with st.expander("Show all six MPU6050 axis graphs"):
        for field in ["Ax_g", "Ay_g", "Az_g", "Gx_deg_s", "Gy_deg_s", "Gz_deg_s"]:
            st.subheader(field)
            plot_sensor(field, field)

elif page == "AI Fault Prediction":
    st.header("Continuous AI Motor Fault Prediction")
    st.caption(f"Model: trained Extra Trees pipeline · Abnormal probability threshold: {ABNORMAL_THRESHOLD:.0%} · Inputs: the exact 10 trained features")
    if latest is None:
        st.error("AI prediction is waiting for the first live ESP32 reading. Check the receiver and Supabase connection.")
    elif latest_status is None:
        st.error("AI prediction cannot run because one or more required sensor values are missing.")
        st.write(latest_reasons[0])
        st.write({f: latest.get(f) for f in FEATURES})
    else:
        status_col, reason_col = st.columns([1, 2])
        with status_col:
            if latest_status == 0:
                st.success("NORMAL MOTOR CONDITION")
                st.markdown("### Fault: None")
            else:
                st.error("ABNORMAL MOTOR CONDITION")
                st.markdown("### Fault: Possible abnormal condition")
        with reason_col:
            st.metric("Normal Probability", f"{latest_normal_p:.1%}")
            st.metric("Abnormal Probability", f"{latest_abnormal_p:.1%}")
            st.progress(max(0.0, min(1.0, latest_abnormal_p)))
        if latest_status == 1:
            st.subheader("Fault reason / sensor indicators")
            for reason in latest_reasons:
                st.warning(reason)
        else:
            st.info("Fault: None. The latest live reading is below the selected AI abnormal-probability threshold.")
        st.caption("Updated from the newest Supabase reading. Reasons are threshold-based indicators, not proof of the physical root cause.")
    st.subheader("Latest live sensor inputs")
    if latest:
        st.dataframe(pd.DataFrame([{"Sensor": k, "Latest value": latest.get(k)} for k in FEATURES]), hide_index=True, use_container_width=True)
    st.warning("Experimental AI model: use the dashboard as a monitoring aid, not as the only protection or safety control for the motor.")

elif page == "Dataset":
    st.header("Motor Sensor Dataset")
    st.write(f"Historical dataset shape: {historical_df.shape}")
    st.dataframe(historical_df, use_container_width=True)
    st.download_button("Download Historical Dataset CSV", historical_df.to_csv(index=False).encode("utf-8"), "motor_sensor_dataset.csv", "text/csv")
    if not live_df.empty:
        st.subheader("Latest live readings")
        st.dataframe(live_df, use_container_width=True)
        st.download_button("Download Live Readings CSV", live_df.to_csv(index=False).encode("utf-8"), "live_motor_readings.csv", "text/csv")

elif page == "AI Model Performance":
    st.header("AI Model Performance")
    st.caption("5-fold stratified cross-validation on labelled historical records")
    valid = historical_df[FEATURES + ["label"]].copy()
    for col in FEATURES: valid[col] = pd.to_numeric(valid[col], errors="coerce")
    valid["label"] = pd.to_numeric(valid["label"], errors="coerce")
    valid = valid.dropna(subset=["label"])
    y = valid["label"].astype(int)
    if y.nunique() < 2 or y.value_counts().min() < 5:
        st.error("Not enough examples in each class for 5-fold stratified cross-validation.")
    else:
        from sklearn.base import clone
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
        @st.cache_data(show_spinner="Evaluating model...")
        def evaluate(_model, X, y_values):
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            pred = cross_val_predict(clone(_model), X, y_values, cv=cv)
            return accuracy_score(y_values, pred), precision_score(y_values, pred, zero_division=0), recall_score(y_values, pred, zero_division=0), f1_score(y_values, pred, zero_division=0), confusion_matrix(y_values, pred, labels=[0, 1]), classification_report(y_values, pred, labels=[0, 1], target_names=["Normal", "Abnormal"], output_dict=True, zero_division=0)
        try:
            acc, prec, rec, f1, cm, report = evaluate(model, valid[FEATURES], y)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{acc:.2%}"); m2.metric("Precision", f"{prec:.2%}"); m3.metric("Recall", f"{rec:.2%}"); m4.metric("F1 Score", f"{f1:.2%}")
            st.subheader("Confusion Matrix")
            st.plotly_chart(px.imshow(pd.DataFrame(cm, index=["Actual Normal", "Actual Abnormal"], columns=["Predicted Normal", "Predicted Abnormal"]), text_auto=True, aspect="auto"), use_container_width=True)
            st.subheader("Classification Report")
            st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
            classifier = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
            if hasattr(classifier, "feature_importances_"):
                imp = pd.DataFrame({"Feature": FEATURES, "Importance": classifier.feature_importances_}).sort_values("Importance", ascending=True)
                st.plotly_chart(px.bar(imp, x="Importance", y="Feature", orientation="h", title="Extra Trees Feature Importance"), use_container_width=True)
        except Exception as exc:
            st.error(f"Model evaluation failed: {exc}")

elif page == "AI Algorithm Comparison":
    st.header("AI Algorithm Comparison")
    comparison = pd.DataFrame([
        {"Algorithm":"Extra Trees", "Accuracy (%)":65.24, "Precision (%)":68.95, "Recall (%)":74.70, "F1 Score (%)":71.42, "Balanced Accuracy (%)":63.32},
        {"Algorithm":"Random Forest", "Accuracy (%)":65.43, "Precision (%)":69.53, "Recall (%)":74.85, "F1 Score (%)":71.33, "Balanced Accuracy (%)":63.81},
        {"Algorithm":"SVM", "Accuracy (%)":69.24, "Precision (%)":86.06, "Recall (%)":56.36, "F1 Score (%)":67.06, "Balanced Accuracy (%)":72.21},
        {"Algorithm":"KNN", "Accuracy (%)":63.33, "Precision (%)":70.74, "Recall (%)":61.36, "F1 Score (%)":64.69, "Balanced Accuracy (%)":63.88},
        {"Algorithm":"Logistic Regression", "Accuracy (%)":64.33, "Precision (%)":77.06, "Recall (%)":54.70, "F1 Score (%)":62.52, "Balanced Accuracy (%)":66.52},
    ])
    st.dataframe(comparison.sort_values("F1 Score (%)", ascending=False), use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(comparison.sort_values("F1 Score (%)"), x="F1 Score (%)", y="Algorithm", orientation="h", title="Algorithm F1 Score Comparison"), use_container_width=True)
    st.plotly_chart(px.bar(comparison.melt(id_vars="Algorithm", value_vars=["Accuracy (%)", "Balanced Accuracy (%)"], var_name="Metric", value_name="Score (%)"), x="Algorithm", y="Score (%)", color="Metric", barmode="group"), use_container_width=True)
    st.info("These are the earlier benchmark results. The deployed Extra Trees model's current cross-validation results are shown on the AI Model Performance page.")

# Streamlit rerun refreshes the newest Supabase sample and recalculates the AI decision.
if st_autorefresh is not None:
    st_autorefresh(interval=1000, key="motor_live_refresh")
else:
    st.warning("Install streamlit-autorefresh in requirements.txt to enable automatic one-second refresh.")
