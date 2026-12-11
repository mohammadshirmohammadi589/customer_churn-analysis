import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
from pathlib import Path
import pickle

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "voting_classifier_final_model.pkl"
)

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)
DEMO_DATA_PATH = APP_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

FEATURES = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges",
]
NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

st.set_page_config(
    page_title="RetentionIQ | Churn Intelligence",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.hero {padding: 1.25rem 1.4rem; border: 1px solid #d9e2ec; border-radius: 14px;
       background: linear-gradient(110deg, #f4f8fc, #ffffff);}
.hero h1 {margin: 0 0 .35rem 0; font-size: 2rem;}
.hero p {margin: 0; color: #526579;}
.small-note {font-size: .88rem; color: #637487;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model(path_string, modified_time):
    return joblib.load(path_string)

def prepare_input(raw):
    """Validate and prepare data using the exact feature names expected by this model."""
    missing = [c for c in FEATURES if c not in raw.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    X = raw[FEATURES].copy()

    # Clean numeric fields. The source Telco CSV stores TotalCharges as text.
    for col in NUMERIC_COLUMNS:
        X[col] = pd.to_numeric(
            X[col].astype(str).str.strip().replace({"": np.nan, "nan": np.nan}),
            errors="coerce",
        )
    # In the IBM Telco dataset, blank TotalCharges
    # values belong to customers with zero tenure.
    zero_tenure = X["tenure"].eq(0)

    X.loc[zero_tenure & X["TotalCharges"].isna(), "TotalCharges"] = 0

    # Reject any remaining invalid numeric values.
    if X[NUMERIC_COLUMNS].isna().any().any():
        bad = X[NUMERIC_COLUMNS].isna().sum()
        details = [f"{c}: {int(n)}" for c, n in bad.items() if n > 0]
        raise ValueError("Invalid numeric values: " + "; ".join(details))

    # Preserve category values and normalize whitespace.
    for col in X.select_dtypes(include=["object"]).columns:
        X[col] = X[col].astype(str).str.strip()

    if X["customerID"].eq("").any():
        raise ValueError("customerID contains blank values.")
    return X

def score_customers(model, X):
    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model does not support predict_proba().")
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(
            f"Model classes are {classes}. Expected class 1 to represent Churn = Yes."
        )
    probs = model.predict_proba(X)
    churn_idx = classes.index(1)
    scored = X.copy()
    scored["Churn_Probability"] = probs[:, churn_idx]
    scored["Predicted_Churn"] = (scored["Churn_Probability"] >= 0.50).astype(int)
    return scored

@st.cache_data(show_spinner=False)
def cached_score_customers(model_path, modified_time, X):
    model = load_model(model_path, modified_time)
    return score_customers(model, X)

def money(value):
    return f"${value:,.0f}"

st.markdown("""
<div class="hero">
  <h1>RetentionIQ</h1>
  <p>Customer Churn Intelligence · Identify at-risk customers and prioritize retention actions</p>
</div>
""", unsafe_allow_html=True)

st.info(
    "Demo powered by IBM Telco data. "
    "Predictions are illustrative and based on the supplied churn model. "
    "Customer data is not saved by this app."
)

if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Place voting_classifier_final_model.pkl in the same "
        "folder as app.py, then restart the app."
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load the model artifact: {exc}")
    st.stop()

with st.sidebar:
    st.header("Data source")
    source = st.radio(
        "Choose the dataset",
        ["Built-in demo CSV", "Upload client dataset"],
        help="The uploaded file must contain the exact columns expected by the trained model.",
    )
    uploaded = None
    if source == "Upload client dataset":
        uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
    st.divider()
    st.caption("Model: supplied serialized pipeline")
    st.caption("Prediction class: 1 = Churn / Yes")

raw = None
source_label = ""
if source == "Built-in demo CSV":
    if not DEMO_DATA_PATH.exists():
        st.error(
            "Demo CSV not found. Place WA_Fn-UseC_-Telco-Customer-Churn.csv "
            "in the same folder as app.py, or choose Upload client dataset."
        )
        st.stop()
    try:
        raw = pd.read_csv(DEMO_DATA_PATH)
        source_label = "IBM Telco demo dataset"
    except Exception as exc:
        st.error(f"Could not read demo CSV: {exc}")
        st.stop()
else:
    if uploaded is None:
        st.warning("Upload a compatible CSV or Excel file to continue.")
        st.stop()
    try:
        raw = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        source_label = f"Uploaded file: {uploaded.name}"
    except Exception as exc:
        st.error(f"Could not read the uploaded file: {exc}")
        st.stop()

try:
    X = prepare_input(raw)
    with st.spinner("Analyzing customer data..."):
        scored = cached_score_customers(
            str(MODEL_PATH),
            MODEL_PATH.stat().st_mtime,
            X
        )
        
except Exception as exc:
    st.error(f"Dataset validation / prediction stopped: {exc}")
    st.markdown(
        "This model was trained on the IBM Telco feature schema. A different business "
        "dataset (for example, a generic e-commerce or SaaS export) cannot be scored "
        "directly without a separately validated mapping or a retrained model."
    )
    st.stop()

st.caption(f"Data source: {source_label} · {len(scored):,} customer records scored")

with st.sidebar:
    threshold = st.slider(
        "High-risk threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="A configurable operating threshold, not a statistically optimized cutoff.",
    )

scored["Risk_Level"] = np.select(
    [
        scored["Churn_Probability"] >= max(threshold, 0.75),
        scored["Churn_Probability"] >= threshold,
    ],
    ["High", "At risk"],
    default="Lower risk",
)
# Use the selected threshold consistently for the operational at-risk group.
at_risk = scored[scored["Churn_Probability"] >= threshold].copy()
at_risk = at_risk.sort_values("Churn_Probability", ascending=False)
high_risk_count = int((scored["Churn_Probability"] >= max(threshold, 0.75)).sum())
monthly_exposure = float(at_risk["MonthlyCharges"].sum())
average_probability = float(scored["Churn_Probability"].mean())

st.subheader("Executive overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers scored", f"{len(scored):,}")
c2.metric("Customers at risk", f"{len(at_risk):,}", f"{len(at_risk)/len(scored):.1%} of scored")
c3.metric("High-risk customers", f"{high_risk_count:,}")
c4.metric("Monthly charges at risk", money(monthly_exposure))

st.caption(
    f"Average predicted churn probability across this dataset: {average_probability:.1%}. "
    "Monthly charges at risk are the current monthly charges associated with flagged "
    "customers—not profit, guaranteed savings, or recovered revenue."
)

left, right = st.columns([1.05, 1])
with left:
    st.subheader("Predicted risk distribution")
    risk_counts = scored["Risk_Level"].value_counts().reindex(
        ["High", "At risk", "Lower risk"], fill_value=0
    ).rename_axis("Risk group").reset_index(name="Customers")
    fig = px.bar(risk_counts, x="Risk group", y="Customers", color="Risk group",
                 text="Customers", title=None)
    fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
with right:
    st.subheader("Churn probability")
    fig2 = px.histogram(
        scored, x="Churn_Probability", nbins=20,
        labels={"Churn_Probability": "Predicted churn probability"},
    )
    fig2.add_vline(x=threshold, line_dash="dash", annotation_text="Selected threshold")
    fig2.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig2, use_container_width=True)

st.divider()
st.subheader("Prioritized retention list")
st.write(
    "Customers are ordered by predicted churn probability. Use this as a review queue "
    "for a retention team; it is not a guarantee that a customer will leave."
)
display_cols = [
    "customerID", "Churn_Probability", "Risk_Level", "tenure",
    "Contract", "MonthlyCharges", "InternetService", "TechSupport",
]
display = at_risk[display_cols].copy()
display["Churn_Probability"] = (display["Churn_Probability"] * 100).round(1).astype(str) + "%"
st.dataframe(display, use_container_width=True, hide_index=True)
csv_bytes = at_risk[display_cols].to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "Download prioritized customer list (CSV)",
    data=csv_bytes,
    file_name="retentioniq_prioritized_customers.csv",
    mime="text/csv",
)

st.divider()
st.subheader("Retention opportunities")
st.caption("Patterns below describe the flagged group. They are descriptive signals, not proven causes of churn.")

def top_share(frame, col, label):
    if frame.empty:
        return None
    counts = frame[col].astype(str).value_counts(normalize=True)
    if counts.empty:
        return None
    return (label, str(counts.index[0]), float(counts.iloc[0]))

if at_risk.empty:
    st.success("No customers meet the selected probability threshold.")
else:
    patterns = []
    for col, label in [
        ("Contract", "Most common contract"),
        ("InternetService", "Most common internet service"),
        ("TechSupport", "Most common tech support status"),
        ("PaymentMethod", "Most common payment method"),
    ]:
        item = top_share(at_risk, col, label)
        if item:
            patterns.append(item)

    pcols = st.columns(2)
    for i, (label, value, share) in enumerate(patterns):
        with pcols[i % 2]:
            st.metric(label, value, f"{share:.0%} of flagged customers")

    actions = [
        ("Month-to-month contracts",
         "Review renewal timing and test a relevant longer-term plan or renewal incentive. "
         "Measure conversion and retained customers; avoid blanket discounts."),
        ("Low tenure customers",
         "Pilot an onboarding check-in, setup assistance, and early-life service follow-up. "
         "Track activation, support contacts, and 30/60/90-day retention."),
        ("No tech support",
         "Offer a targeted support education message or a service check where appropriate. "
         "Track support uptake and subsequent churn."),
        ("High monthly charges",
         "Review plan fit and bill clarity before offering discounts. Test plan guidance "
         "against a holdout group and monitor margin as well as retention."),
    ]
    st.markdown("**Suggested actions to test**")
    for heading, body in actions:
        st.markdown(f"- **{heading}:** {body}")

st.divider()
st.subheader("Retention value scenario")
st.write(
    "Illustrative scenario only. This estimates potential revenue associated with "
    "customers retained under user-selected assumptions; it does not calculate profit "
    "or predict guaranteed savings."
)
s1, s2 = st.columns(2)
with s1:
    success_rate = st.slider("Assumed share of flagged customers retained", 0, 100, 20, 5)
with s2:
    months = st.slider("Assumed months retained", 1, 24, 6, 1)
scenario_value = monthly_exposure * (success_rate / 100) * months
st.metric("Illustrative revenue retained", money(scenario_value))
st.caption(
    f"Formula: {money(monthly_exposure)} monthly charges at risk × "
    f"{success_rate}% assumed retention × {months} months. "
    "Excludes costs, discounts, margins, timing effects, and uncertainty."
)

with st.expander("Methodology and limitations"):
    st.markdown("""
    - Predictions are generated by the supplied serialized preprocessing + SMOTE + classifier pipeline.
    - The model's class `1` is treated as `Churn = Yes`, based on the project checks supplied by the developer.
    - The threshold is configurable and is not claimed to be optimal.
    - The dashboard does not display model accuracy as a validated out-of-sample metric.
    - This model expects the IBM Telco schema. Other datasets require explicit schema and category mapping validation or model retraining.
    - Customer attributes and observed group patterns are descriptive. They do not establish causal reasons for churn.
    - Financial scenario values are hypothetical revenue illustrations, not profit or guaranteed savings.
    """)
