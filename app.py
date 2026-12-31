import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import make_column_transformer  # noqa: F401
from sklearn.preprocessing import StandardScaler  # noqa: F401

from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="Medical Cost Risk Prediction",
    page_icon="🏥",
    layout="wide",
)

REMOVED_COLUMNS = {
    "person_id",
    "monthly_premium",
    "annual_medical_cost",
    "annual_premium",
    "total_claims_paid",
    "avg_claim_amount",
    "claims_count",
}

FEATURE_COLUMNS = [
    "age", "sex", "region", "urban_rural", "income", "education",
    "marital_status", "employment_status", "household_size", "dependents",
    "bmi", "smoker", "alcohol_freq", "visits_last_year",
    "hospitalizations_last_3yrs", "days_hospitalized_last_3yrs",
    "medication_count", "systolic_bp", "diastolic_bp", "ldl", "hba1c",
    "plan_type", "network_tier", "deductible", "copay", "policy_term_years",
    "policy_changes_last_2yrs", "provider_quality", "risk_score",
    "chronic_count", "hypertension", "diabetes",
    "asthma", "copd", "cardiovascular_disease", "cancer_history",
    "kidney_disease", "liver_disease", "arthritis", "mental_health",
    "proc_imaging_count", "proc_surgery_count", "proc_physio_count",
    "proc_consult_count", "proc_lab_count", "is_high_risk",
    "had_major_procedure",
]

CATEGORICAL_OPTIONS = {
    "sex": ["Female", "Male", "Other"],
    "region": ["North", "Central", "West", "South", "East"],
    "urban_rural": ["Suburban", "Urban", "Rural"],
    "education": ["Doctorate", "No HS", "HS", "Some College", "Masters", "Bachelors"],
    "marital_status": ["Married", "Single", "Divorced", "Widowed"],
    "employment_status": ["Retired", "Employed", "Self-employed", "Unemployed"],
    "smoker": ["Never", "Current", "Former"],
    "alcohol_freq": ["None / Missing", "Weekly", "Daily", "Occasional"],
    "plan_type": ["PPO", "POS", "HMO", "EPO"],
    "network_tier": ["Bronze", "Gold", "Platinum", "Silver"],
}

BINARY_FLAGS = [
    "hypertension", "diabetes", "asthma", "copd",
    "cardiovascular_disease", "cancer_history", "kidney_disease",
    "liver_disease", "arthritis", "mental_health",
    "is_high_risk", "had_major_procedure",
]

DEFAULT_VALUES = {
    "age": 42,
    "sex": "Female",
    "region": "North",
    "urban_rural": "Urban",
    "income": 55000.0,
    "education": "Bachelors",
    "marital_status": "Married",
    "employment_status": "Employed",
    "household_size": 3,
    "dependents": 1,
    "bmi": 26.5,
    "smoker": "Never",
    "alcohol_freq": "None / Missing",
    "visits_last_year": 3,
    "hospitalizations_last_3yrs": 0,
    "days_hospitalized_last_3yrs": 0,
    "medication_count": 2,
    "systolic_bp": 120.0,
    "diastolic_bp": 80.0,
    "ldl": 110.0,
    "hba1c": 5.5,
    "plan_type": "PPO",
    "network_tier": "Silver",
    "deductible": 1500.0,
    "copay": 25.0,
    "policy_term_years": 3,
    "policy_changes_last_2yrs": 0,
    "provider_quality": 4.0,
    "risk_score": 0.35,
    "chronic_count": 0,
    "hypertension": 0,
    "diabetes": 0,
    "asthma": 0,
    "copd": 0,
    "cardiovascular_disease": 0,
    "cancer_history": 0,
    "kidney_disease": 0,
    "liver_disease": 0,
    "arthritis": 0,
    "mental_health": 0,
    "proc_imaging_count": 1,
    "proc_surgery_count": 0,
    "proc_physio_count": 0,
    "proc_consult_count": 2,
    "proc_lab_count": 3,
    "is_high_risk": 0,
    "had_major_procedure": 0,
}

HIGH_RISK_PRESET = {
    **DEFAULT_VALUES,
    "age": 68,
    "employment_status": "Retired",
    "bmi": 34.2,
    "smoker": "Current",
    "visits_last_year": 14,
    "hospitalizations_last_3yrs": 3,
    "days_hospitalized_last_3yrs": 12,
    "medication_count": 9,
    "systolic_bp": 158.0,
    "diastolic_bp": 96.0,
    "ldl": 185.0,
    "hba1c": 8.4,
    "risk_score": 0.88,
    "chronic_count": 4,
    "hypertension": 1,
    "diabetes": 1,
    "cardiovascular_disease": 1,
    "arthritis": 1,
    "proc_imaging_count": 5,
    "proc_surgery_count": 2,
    "proc_consult_count": 7,
    "proc_lab_count": 9,
    "is_high_risk": 1,
    "had_major_procedure": 1,
}


def apply_custom_theme(theme_name: str):
    sidebar_text = "#e2e8f0"
    sidebar_muted = "#cbd5e1"

    if theme_name == "Soft Slate":
        bg_css = """
        background:
            radial-gradient(circle at 12% 15%, rgba(14, 165, 233, 0.14), transparent 36%),
            radial-gradient(circle at 88% 10%, rgba(20, 184, 166, 0.14), transparent 38%),
            linear-gradient(160deg, #f8fafc 0%, #eef2f7 100%);
        color: #0f172a;
        """
        main_label_color = "#0f172a"
        card_bg = "rgba(15, 23, 42, 0.82)"
        card_border = "rgba(15, 23, 42, 0.14)"
        hero_bg = "linear-gradient(120deg, rgba(15, 118, 110, 0.12), rgba(2, 132, 199, 0.12))"
        sub_color = "#334155"
    else:
        bg_css = """
        background:
            radial-gradient(circle at 15% 15%, rgba(20, 184, 166, 0.18), transparent 38%),
            radial-gradient(circle at 85% 12%, rgba(56, 189, 248, 0.14), transparent 40%),
            linear-gradient(160deg, #070d16 0%, #0d1726 55%, #09111e 100%);
        color: #f1f5f9;
        """
        main_label_color = "#f1f5f9"
        card_bg = "rgba(15, 23, 42, 0.68)"
        card_border = "rgba(148, 163, 184, 0.16)"
        hero_bg = "linear-gradient(120deg, rgba(20, 184, 166, 0.16), rgba(14, 165, 233, 0.14))"
        sub_color = "#94a3b8"

    st.markdown(
        f"""
        <style>
            .stApp {{
                {bg_css}
            }}
            [data-testid="stMain"] label,
            [data-testid="stMain"] .stWidgetLabel p,
            [data-testid="stMain"] .stExpander summary span,
            [data-testid="stMain"] h1,
            [data-testid="stMain"] h2,
            [data-testid="stMain"] h3 {{
                color: {main_label_color};
            }}
            [data-testid="stSidebar"] {{
                background: rgba(15, 23, 42, 0.72);
                backdrop-filter: blur(12px);
                border-right: 1px solid {card_border};
                color: {sidebar_text};
            }}
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3,
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] p,
            [data-testid="stSidebar"] span {{
                color: {sidebar_text};
            }}
            [data-testid="stSidebar"] .stMarkdown p {{
                color: {sidebar_muted};
            }}
            [data-testid="stSidebar"] .stButton > button {{
                background: #e2e8f0;
                color: #334155;
                border: 1px solid rgba(148, 163, 184, 0.35);
                font-weight: 600;
                transition: all 0.18s ease;
            }}
            [data-testid="stSidebar"] .stButton > button p,
            [data-testid="stSidebar"] .stButton > button span {{
                color: #334155;
            }}
            [data-testid="stSidebar"] .stButton > button:hover {{
                background: #1e293b;
                color: #ffffff;
                border-color: #38bdf8;
            }}
            [data-testid="stSidebar"] .stButton > button:hover p,
            [data-testid="stSidebar"] .stButton > button:hover span {{
                color: #ffffff;
            }}
            .hero-banner {{
                background: {hero_bg};
                border: 1px solid {card_border};
                border-radius: 16px;
                padding: 1.25rem 1.5rem;
                margin-bottom: 1.1rem;
                backdrop-filter: blur(10px);
            }}
            .hero-banner h1 {{
                margin: 0 0 0.35rem 0;
                font-size: 1.85rem;
                font-weight: 700;
            }}
            .hero-banner p {{
                margin: 0;
                color: {sub_color};
                font-size: 0.96rem;
            }}
            [data-testid="stMetric"] {{
                background: {card_bg};
                border: 1px solid {card_border};
                border-radius: 14px;
                padding: 0.9rem 1rem;
                backdrop-filter: blur(8px);
            }}
            [data-testid="stMetric"] [data-testid="stMetricLabel"],
            [data-testid="stMetric"] [data-testid="stMetricLabel"] p,
            [data-testid="stMetric"] [data-testid="stMetricValue"],
            [data-testid="stMetric"] [data-testid="stMetricValue"] div {{
                color: #ffffff;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_values_to_state(values: dict):
    for col in FEATURE_COLUMNS:
        st.session_state[f"inp_{col}"] = values.get(col, DEFAULT_VALUES[col])


def engineer_features(df):
    df = df.copy()

    if "systolic_bp" in df.columns and "diastolic_bp" in df.columns:
        df["pulse_pressure"] = df["systolic_bp"] - df["diastolic_bp"]

    proc_cols = [
        c for c in df.columns if c.startswith("proc_") and c.endswith("_count")
    ]
    if proc_cols:
        df["total_procedures_count"] = df[proc_cols].sum(axis=1)

    cols_to_drop = list(REMOVED_COLUMNS | {"systolic_bp", "diastolic_bp"}) + proc_cols
    df = df.drop(columns=cols_to_drop, errors="ignore")

    return df


class RiskRankEncoder(BaseEstimator, TransformerMixin):

    def __init__(self):
        self.mappings_ = {}

    def fit(self, X, y):
        X_df = pd.DataFrame(X).copy()
        y_ser = pd.Series(y, index=X_df.index)

        for col in X_df.columns:
            ones_count = X_df[y_ser == 1][col].value_counts()

            all_cats = X_df[col].dropna().unique()
            for cat in all_cats:
                if cat not in ones_count:
                    ones_count[cat] = 0

            ones_count = ones_count.sort_values(ascending=True)

            self.mappings_[col] = {
                cat: rank for rank, cat in enumerate(ones_count.index)
            }

        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for col, mapping in self.mappings_.items():
            X_df[col] = X_df[col].map(mapping).fillna(-1)
        return X_df

    def get_feature_names_out(self, input_features=None):
        return input_features


@st.cache_resource
def load_artifacts(models_dir: str = "models"):
    prep_path = os.path.join(models_dir, "preprocessor.joblib")
    xgb_path = os.path.join(models_dir, "xgboost.joblib")
    mlp_path = os.path.join(models_dir, "mlp_model.keras")

    preprocessor = joblib.load(prep_path) if os.path.exists(prep_path) else None
    xgb_model = joblib.load(xgb_path) if os.path.exists(xgb_path) else None
    mlp_model = load_model(mlp_path) if os.path.exists(mlp_path) else None
    return preprocessor, xgb_model, mlp_model


def prepare_input_df(values: dict) -> pd.DataFrame:
    cleaned = {}
    for col in FEATURE_COLUMNS:
        if col in REMOVED_COLUMNS:
            continue
        val = values.get(col, DEFAULT_VALUES[col])
        if col == "alcohol_freq" and val == "None / Missing":
            val = np.nan
        cleaned[col] = val
    return pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)


def predict_models(df_raw: pd.DataFrame, preprocessor, xgb_model, mlp_model):
    results = {}

    X_processed = None
    if preprocessor is not None:
        X_processed = preprocessor.transform(df_raw)
        if hasattr(X_processed, "toarray"):
            X_processed = X_processed.toarray()

    if xgb_model is not None:
        if isinstance(xgb_model, Pipeline) or hasattr(xgb_model, "named_steps"):
            prob = float(xgb_model.predict_proba(df_raw)[0, 1])
        else:
            x_in = X_processed if X_processed is not None else df_raw
            prob = float(xgb_model.predict_proba(x_in)[0, 1])
        results["XGBoost"] = prob

    if mlp_model is not None and X_processed is not None:
        raw_pred = mlp_model.predict(X_processed, verbose=0)
        prob = float(np.asarray(raw_pred).reshape(-1)[0])
        results["MLP Neural Network"] = prob

    return results


# Initialize session_state values once
for k, v in DEFAULT_VALUES.items():
    st.session_state.setdefault(f"inp_{k}", v)

# Sidebar controls
st.sidebar.header("🎨 Appearance & Settings")
theme_choice = st.sidebar.selectbox("Background Style", ["Clinical Dark", "Soft Slate"])
apply_custom_theme(theme_choice)

threshold = st.sidebar.slider("Risk Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
selected_model_view = st.sidebar.radio("Display Mode", ["Both Models", "XGBoost Only", "MLP Only"])

st.sidebar.markdown("**Quick Patient Presets**")
p_col1, p_col2 = st.sidebar.columns(2)
with p_col1:
    if st.button("Low Risk", use_container_width=True):
        apply_values_to_state(DEFAULT_VALUES)
        st.rerun()
with p_col2:
    if st.button("High Risk", use_container_width=True):
        apply_values_to_state(HIGH_RISK_PRESET)
        st.rerun()

# Hero banner
st.markdown(
    """
    <div class="hero-banner">
        <h1>🏥 Medical Cost Risk Prediction</h1>
        <p>Annual medical cost &gt; $3,000 ke threshold par <strong>High Risk (1)</strong> vs <strong>Low Risk (0)</strong> ka andaza lagayein.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

preprocessor, xgb_model, mlp_model = load_artifacts("models")

missing = []
if xgb_model is None:
    missing.append("models/xgboost.joblib")
if mlp_model is None:
    missing.append("models/mlp_model.keras")
if preprocessor is None and not isinstance(xgb_model, Pipeline):
    missing.append("models/preprocessor.joblib")

if missing:
    st.warning(f"Yeh files nahi mileen: `{', '.join(missing)}`. Pehle training script chala kar `models/` folder banayein.")

# ---------------- SELECTIVE / KEY INPUTS ----------------
st.subheader("1. Key Profile & Selective Inputs")
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.selectbox("Sex", CATEGORICAL_OPTIONS["sex"], key="inp_sex")
    st.selectbox("Region", CATEGORICAL_OPTIONS["region"], key="inp_region")
    st.selectbox("Urban / Rural", CATEGORICAL_OPTIONS["urban_rural"], key="inp_urban_rural")
    st.number_input("Age", min_value=0, max_value=120, step=1, key="inp_age")

with c2:
    st.selectbox("Education", CATEGORICAL_OPTIONS["education"], key="inp_education")
    st.selectbox("Marital Status", CATEGORICAL_OPTIONS["marital_status"], key="inp_marital_status")
    st.selectbox("Employment Status", CATEGORICAL_OPTIONS["employment_status"], key="inp_employment_status")
    st.number_input("Annual Income ($)", min_value=0.0, step=1000.0, key="inp_income")

with c3:
    st.selectbox("Smoker", CATEGORICAL_OPTIONS["smoker"], key="inp_smoker")
    st.selectbox("Alcohol Frequency", CATEGORICAL_OPTIONS["alcohol_freq"], key="inp_alcohol_freq")
    st.selectbox("Plan Type", CATEGORICAL_OPTIONS["plan_type"], key="inp_plan_type")
    st.selectbox("Network Tier", CATEGORICAL_OPTIONS["network_tier"], key="inp_network_tier")

with c4:
    st.number_input("BMI", min_value=10.0, max_value=80.0, step=0.1, key="inp_bmi")
    st.number_input("Risk Score", min_value=0.0, max_value=10.0, step=0.01, key="inp_risk_score")
    st.number_input("Chronic Count", min_value=0, max_value=20, step=1, key="inp_chronic_count")

# ---------------- REMAINING CLINICAL, CLAIMS & POLICY INPUTS ----------------
st.subheader("2. Additional Clinical, Claims & Procedures Details")

with st.expander("🩺 Vitals, Visits & Lab Metrics"):
    v1, v2, v3, v4 = st.columns(4)
    with v1:
        st.number_input("Visits Last Year", min_value=0, max_value=200, step=1, key="inp_visits_last_year")
        st.number_input("Hospitalizations (3 Yrs)", min_value=0, max_value=50, step=1, key="inp_hospitalizations_last_3yrs")
    with v2:
        st.number_input("Days Hospitalized (3 Yrs)", min_value=0, max_value=365, step=1, key="inp_days_hospitalized_last_3yrs")
        st.number_input("Medication Count", min_value=0, max_value=100, step=1, key="inp_medication_count")
    with v3:
        st.number_input("Systolic BP", min_value=60.0, max_value=260.0, step=1.0, key="inp_systolic_bp")
        st.number_input("Diastolic BP", min_value=30.0, max_value=160.0, step=1.0, key="inp_diastolic_bp")
    with v4:
        st.number_input("LDL", min_value=10.0, max_value=400.0, step=1.0, key="inp_ldl")
        st.number_input("HbA1c", min_value=3.0, max_value=20.0, step=0.1, key="inp_hba1c")

with st.expander("📋 Chronic Conditions & Flags (0 = No, 1 = Yes)"):
    flag_cols = st.columns(4)
    for idx, flag in enumerate(BINARY_FLAGS):
        with flag_cols[idx % 4]:
            st.selectbox(flag.replace("_", " ").title(), [0, 1], key=f"inp_{flag}")

with st.expander("💳 Insurance Policy & Procedures"):
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.number_input("Household Size", min_value=1, max_value=25, step=1, key="inp_household_size")
        st.number_input("Dependents", min_value=0, max_value=20, step=1, key="inp_dependents")
    with p2:
        st.number_input("Deductible ($)", min_value=0.0, step=100.0, key="inp_deductible")
        st.number_input("Copay ($)", min_value=0.0, step=5.0, key="inp_copay")
    with p3:
        st.number_input("Policy Term (Years)", min_value=0, max_value=30, step=1, key="inp_policy_term_years")
        st.number_input("Policy Changes (2 Yrs)", min_value=0, max_value=20, step=1, key="inp_policy_changes_last_2yrs")
    with p4:
        st.number_input("Provider Quality", min_value=0.0, max_value=10.0, step=0.1, key="inp_provider_quality")
        st.number_input("Imaging Count", min_value=0, max_value=100, step=1, key="inp_proc_imaging_count")
        st.number_input("Surgery Count", min_value=0, max_value=50, step=1, key="inp_proc_surgery_count")
        st.number_input("Physio Count", min_value=0, max_value=200, step=1, key="inp_proc_physio_count")
        st.number_input("Consult Count", min_value=0, max_value=200, step=1, key="inp_proc_consult_count")
        st.number_input("Lab Count", min_value=0, max_value=200, step=1, key="inp_proc_lab_count")

# ---------------- PREDICT BUTTON ----------------
st.divider()
if st.button("🔮 Predict Medical Cost Risk", type="primary", use_container_width=True):
    current_values = {col: st.session_state[f"inp_{col}"] for col in FEATURE_COLUMNS}
    df_input = prepare_input_df(current_values)
    probs = predict_models(df_input, preprocessor, xgb_model, mlp_model)

    if selected_model_view == "XGBoost Only":
        probs = {k: v for k, v in probs.items() if k == "XGBoost"}
    elif selected_model_view == "MLP Only":
        probs = {k: v for k, v in probs.items() if "MLP" in k}

    if not probs:
        st.error("Koi loaded model prediction ke liye available nahi hai.")
    else:
        res_cols = st.columns(len(probs))
        for col_ui, (model_name, prob) in zip(res_cols, probs.items()):
            pred_class = int(prob >= threshold)
            label = "HIGH RISK (1)" if pred_class == 1 else "LOW RISK (0)"
            with col_ui:
                st.metric(
                    label=f"{model_name} — {label}",
                    value=f"{prob:.2%}",
                    delta=f"Threshold: {threshold:.0%}",
                    delta_color="inverse" if pred_class == 1 else "normal",
                )
                st.progress(min(max(prob, 0.0), 1.0))

        with st.expander("View Input Record Sent to Model"):
            st.dataframe(df_input, use_container_width=True)