"""
Diabetes Risk & Triage — screening app
PCPSPR2601

Tabs:
  1) Risk Assessment  — live single-patient prediction (real trained model)
  2) Cohort Overview   — demographics of the training cohort (real NHANES data)
  3) Risk & Model       — overall risk-tier distribution + model performance

Run with:  streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "diabetes_risk_model.pkl"
FEATURES_PATH = APP_DIR / "screening_feature_list.pkl"
METRICS_PATH = APP_DIR / "model_metrics.json"
DEMO_PATH = APP_DIR / "demographics_summary.json"

st.set_page_config(page_title="Diabetes Risk & Triage", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------
C = {
    "ink": "#14213D",
    "bg": "#F4F6F5",
    "surface": "#FFFFFF",
    "teal": "#0F6B66",
    "tealSoft": "#E4EFEE",
    "low": "#2E7D5B",
    "lowSoft": "#E4F0E9",
    "moderate": "#C97B27",
    "moderateSoft": "#F6EADA",
    "high": "#B23A48",
    "highSoft": "#F5E1E3",
    "line": "#DCE3DF",
    "muted": "#5B6B66",
}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500;600&display=swap');

    .stApp {{ background: {C['bg']}; font-family: 'IBM Plex Sans', sans-serif; }}
    .dt-header {{ font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 2rem;
                  color: {C['ink']}; margin-bottom: 0; }}
    .dt-sub {{ color: {C['muted']}; font-size: 0.9rem; margin-top: 2px; margin-bottom: 1.2rem; }}
    .dt-card {{ background: {C['surface']}; border: 1px solid {C['line']}; border-radius: 12px;
                padding: 16px 18px; height: 100%; }}
    .dt-card .lbl {{ font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
                      letter-spacing: 0.04em; color: {C['muted']}; }}
    .dt-card .val {{ font-family: 'IBM Plex Mono', monospace; font-size: 1.55rem; font-weight: 600;
                      color: {C['ink']}; margin-top: 4px; }}
    .dt-badge {{ display: inline-flex; align-items: center; gap: 6px; padding: 5px 14px;
                 border-radius: 999px; font-weight: 600; font-size: 0.9rem; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
    .stTabs [data-baseweb="tab"] {{ font-weight: 600; font-size: 0.95rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    feature_list = joblib.load(FEATURES_PATH)
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None
    demo = json.loads(DEMO_PATH.read_text()) if DEMO_PATH.exists() else None
    return model, feature_list, metrics, demo


model, screening_features, metrics, demo = load_artifacts()


def risk_category(prob):
    # Thresholds as defined in Diabetes_Risk_Corrected_Main.ipynb.
    # NOTE: calibrated probabilities on the held-out test set topped out well
    # below 1.0 (mean ~0.18, max ~0.73) -- see the Risk & Model tab and
    # README for the calibration finding before treating High Risk counts
    # as final.
    if prob < 0.33:
        return "Low Risk"
    elif prob < 0.66:
        return "Moderate Risk"
    return "High Risk"


ACTION = {
    "Low Risk": "Routine screening interval. Reinforce healthy lifestyle guidance.",
    "Moderate Risk": "Recommend fasting glucose / HbA1c lab confirmation and lifestyle counselling referral.",
    "High Risk": "Recommend prompt clinical follow-up and diagnostic lab confirmation (HbA1c / fasting glucose).",
}
TIER_COLOR = {"Low Risk": C["low"], "Moderate Risk": C["moderate"], "High Risk": C["high"]}
TIER_SOFT = {"Low Risk": C["lowSoft"], "Moderate Risk": C["moderateSoft"], "High Risk": C["highSoft"]}
TIER_ICON = {"Low Risk": "🟢", "Moderate Risk": "🟠", "High Risk": "🔴"}


def kpi(col, label, value, color=None):
    with col:
        st.markdown(
            f"""<div class="dt-card"><div class="lbl">{label}</div>
                <div class="val" style="color:{color or C['ink']}">{value}</div></div>""",
            unsafe_allow_html=True,
        )


def tier_badge(tier):
    st.markdown(
        f"""<span class="dt-badge" style="background:{TIER_SOFT[tier]}; color:{TIER_COLOR[tier]}">
            {TIER_ICON[tier]} {tier}</span>""",
        unsafe_allow_html=True,
    )


st.markdown('<div class="dt-header">🩺 Diabetes Risk &amp; Triage</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="dt-sub">Screening tool only — not a diagnosis · NHANES-trained model · PCPSPR2601</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["🩺 Risk Assessment", "👥 Cohort Overview", "📊 Risk & Model"])

# =======================================================================
# TAB 1 — Risk Assessment
# =======================================================================
with tab1:
    with st.form("intake_form"):
        st.subheader("Patient intake")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age (years)", min_value=20, max_value=100, value=50)
            bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=80.0, value=27.0, step=0.1)
            waist = st.number_input("Waist circumference (cm)", min_value=40.0, max_value=200.0, value=95.0, step=0.1)
        with col2:
            sbp = st.number_input("Systolic BP (mmHg)", min_value=70, max_value=250, value=120)
            dbp = st.number_input("Diastolic BP (mmHg)", min_value=40, max_value=150, value=78)
            gender = st.selectbox("Gender", ["Female", "Male"])
        race = st.selectbox(
            "Race / ethnicity",
            ["Mexican American", "Non-Hispanic White", "Non-Hispanic Black", "Other Hispanic", "Other Race"],
        )
        submitted = st.form_submit_button("Run risk assessment", width='stretch')

    if submitted:
        row = {c: 0 for c in screening_features}
        row["RIDAGEYR"] = age
        row["BMXBMI"] = bmi
        row["BMXWAIST"] = waist
        row["BPXOSY1"] = sbp
        row["BPXODI1"] = dbp
        if "RIAGENDR_Male" in row:
            row["RIAGENDR_Male"] = 1 if gender == "Male" else 0
        race_col = f"RIDRETH1_{race}"
        if race_col in row:
            row[race_col] = 1

        X = pd.DataFrame([row], columns=screening_features)
        prob = float(model.predict_proba(X)[:, 1][0])
        tier = risk_category(prob)

        st.divider()
        gc, rc = st.columns([1, 1.3])
        with gc:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(prob * 100, 1),
                    number={"suffix": "%", "font": {"size": 38, "color": C["ink"]}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": C["muted"]},
                        "bar": {"color": C["ink"], "thickness": 0.22},
                        "bgcolor": "white",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 33], "color": C["lowSoft"]},
                            {"range": [33, 66], "color": C["moderateSoft"]},
                            {"range": [66, 100], "color": C["highSoft"]},
                        ],
                    },
                )
            )
            fig.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width='stretch')
            tier_badge(tier)
        with rc:
            st.markdown("**Recommended action**")
            st.write(ACTION[tier])
            st.markdown("**Patient snapshot**")
            st.write(
                f"{int(age)}y · {gender} · {race} · BMI {bmi:.1f} · "
                f"Waist {waist:.0f}cm · BP {int(sbp)}/{int(dbp)}"
            )

# =======================================================================
# TAB 2 — Cohort Overview
# =======================================================================
with tab2:
    if demo:
        c1, c2, c3, c4 = st.columns(4)
        kpi(c1, "Cohort size", f"{demo['n_total']:,}")
        kpi(c2, "Avg age", f"{demo['avg_age']}y")
        kpi(c3, "Elderly (65+)", f"{demo['pct_elderly']}%")
        kpi(c4, "Diabetes prevalence", f"{demo['diabetes_prevalence_pct']}%", color=C["high"])

        st.markdown("<br>", unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        with g1:
            fig = px.bar(x=demo["age_hist"]["labels"], y=demo["age_hist"]["counts"], title="Age distribution")
            fig.update_traces(marker_color=C["teal"])
            fig.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=300,
                               xaxis_title="Age", yaxis_title="Patients", plot_bgcolor="white")
            st.plotly_chart(fig, width='stretch')
        with g2:
            fig = px.pie(names=list(demo["gender_counts"].keys()), values=list(demo["gender_counts"].values()),
                         title="Gender", hole=0.55, color_discrete_sequence=[C["teal"], C["moderate"]])
            fig.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=300)
            st.plotly_chart(fig, width='stretch')

        g3, g4 = st.columns(2)
        with g3:
            fig = px.bar(x=list(demo["race_counts"].keys()), y=list(demo["race_counts"].values()),
                         title="Race / ethnicity")
            fig.update_traces(marker_color=C["teal"])
            fig.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=320,
                               xaxis_title="", yaxis_title="Patients", plot_bgcolor="white")
            st.plotly_chart(fig, width='stretch')
        with g4:
            fig = px.bar(x=demo["bmi_hist"]["labels"], y=demo["bmi_hist"]["counts"], title="BMI distribution")
            fig.update_traces(marker_color=C["teal"])
            fig.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=320,
                               xaxis_title="BMI (kg/m²)", yaxis_title="Patients", plot_bgcolor="white")
            st.plotly_chart(fig, width='stretch')
        st.caption(f"Cohort = adults (20+), non-pregnant, with a measured HbA1c value — n={demo['n_total']:,} of the raw NHANES sample.")
    else:
        st.info("Run build_demographics_summary.py to generate demographics_summary.json.")

# =======================================================================
# TAB 3 — Risk & Model
# =======================================================================
with tab3:
    if demo:
        tiers = ["Low Risk", "Moderate Risk", "High Risk"]
        tier_counts = [demo["risk_tier_counts"].get(t, 0) for t in tiers]

        r1, r2 = st.columns(2)
        with r1:
            fig = go.Figure(go.Pie(
                labels=tiers, values=tier_counts, hole=0.55,
                marker=dict(colors=[TIER_COLOR[t] for t in tiers]),
            ))
            fig.update_layout(title="Overall risk-tier distribution", margin=dict(t=40, b=10, l=10, r=10), height=320)
            st.plotly_chart(fig, width='stretch')
        with r2:
            bins = demo["risk_prob_hist"]["labels"]
            counts = demo["risk_prob_hist"]["counts"]
            colors = []
            for b in bins:
                lo = float(b.split("-")[0])
                colors.append(C["low"] if lo < 0.33 else C["moderate"] if lo < 0.66 else C["high"])
            fig = go.Figure(go.Bar(x=bins, y=counts, marker_color=colors))
            fig.update_layout(title="Calibrated probability distribution", margin=dict(t=40, b=10, l=10, r=10),
                               height=320, xaxis_title="Predicted probability", yaxis_title="Patients",
                               plot_bgcolor="white", xaxis_tickangle=-45)
            st.plotly_chart(fig, width='stretch')

        p1, p2 = st.columns(2)
        with p1:
            race_prev = demo["diabetes_prevalence_by_race"]
            fig = px.bar(x=list(race_prev.keys()), y=list(race_prev.values()), title="Diabetes prevalence by race (%)")
            fig.update_traces(marker_color=C["teal"])
            fig.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=300, xaxis_title="", yaxis_title="%", plot_bgcolor="white")
            st.plotly_chart(fig, width='stretch')
        with p2:
            gender_prev = demo["diabetes_prevalence_by_gender"]
            fig = px.bar(x=list(gender_prev.keys()), y=list(gender_prev.values()), title="Diabetes prevalence by gender (%)")
            fig.update_traces(marker_color=C["teal"])
            fig.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=300, xaxis_title="", yaxis_title="%", plot_bgcolor="white")
            st.plotly_chart(fig, width='stretch')

    st.divider()
    if metrics:
        st.subheader("Model performance (held-out test set)")
        m1, m2, m3, m4 = st.columns(4)
        kpi(m1, "Best model", metrics["best_model_name"])
        kpi(m2, "CV recall", f"{metrics['cv_recall_mean']:.1%}")
        kpi(m3, "Test AUC", f"{metrics['calibrated_auc']:.3f}")
        kpi(m4, "Recall @0.5", f"{metrics['calibrated_recall']:.1%}", color=C["high"])
        st.caption(
            "⚠ Recall @0.5 dropped sharply after isotonic calibration (vs. the pre-calibration model's "
            "~75% recall) — the High Risk tier rarely fires as a result. Worth reviewing the operating "
            "threshold with the team before this is the final reported number. See README for detail."
        )
