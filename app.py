import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #F8FAFC; }
    section[data-testid="stSidebar"] {
        background-color: white !important;
        border-right: 1px solid #E2E8F0;
    }
    .metric-card {
        background: white;
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);
        margin-bottom: 20px;
    }
    .prob-val {
        font-size: 3.5rem;
        font-weight: 800;
        line-height: 1;
        letter-spacing: -2px;
    }
    h1, h2, h3 { color: #1E293B !important; font-weight: 700 !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model_v3_calibrated.pkl")
    prep  = joblib.load("churn_preprocessor_v3.pkl")
    clf   = model.estimator.named_steps["clf"]
    cat_f = prep.named_transformers_["cat"].feature_names_in_.tolist()
    num_f = prep.named_transformers_["num"].feature_names_in_.tolist()
    ohe   = prep.named_transformers_["cat"]
    feat_names = list(ohe.get_feature_names_out(cat_f)) + num_f
    return model, prep, clf, cat_f, num_f, feat_names

model, prep, clf, cat_features, num_features, all_feat_names = load_artifacts()

def engineer_features(r):
    r = r.copy()
    r["charges_per_tenure"]  = r["MonthlyCharges"] / (r["tenure"] + 1)
    r["is_new_customer"]     = int(r["tenure"] <= 6)
    r["no_support_services"] = int(r["TechSupport"]=="No" and r["OnlineSecurity"]=="No" and r["OnlineBackup"]=="No")
    r["high_value_at_risk"]  = int(r["MonthlyCharges"] > 70 and r["Contract"] == "Month-to-month")
    r["total_services"] = (int(r["PhoneService"]=="Yes") + int(r["InternetService"]!="No") +
                           int(r["OnlineSecurity"]=="Yes") + int(r["TechSupport"]=="Yes") +
                           int(r["StreamingTV"]=="Yes") + int(r["StreamingMovies"]=="Yes"))
    r["fiber_no_security"] = int(r["InternetService"]=="Fiber optic" and r["OnlineSecurity"]=="No")
    return r

TIERS = {
    "CRITICAL": {"color":"#DC2626","bg":"#FEF2F2","icon":"🚨",
                 "action":"Immediate Personal Retention Call",
                 "detail":"Multiple strong churn signals detected. Contact within 24 hours with a targeted retention offer."},
    "HIGH":     {"color":"#D97706","bg":"#FFFBEB","icon":"⚠️",
                 "action":"Priority Outreach (5 Days)",
                 "detail":"Elevated risk profile. Assign to retention queue and prepare a contract upgrade or discount offer."},
    "MEDIUM":   {"color":"#0891B2","bg":"#F0F9FF","icon":"ℹ️",
                 "action":"Targeted Email Campaign",
                 "detail":"Moderate signals present. Add to this month's digital retention campaign."},
    "LOW":      {"color":"#059669","bg":"#F0FDF4","icon":"✅",
                 "action":"Standard Monitoring",
                 "detail":"Low churn risk. No active intervention needed. Re-score next monthly cycle."},
}

def get_tier(prob):
    if prob >= 0.70: return "CRITICAL"
    if prob >= 0.50: return "HIGH"
    if prob >= 0.30: return "MEDIUM"
    return "LOW"

def get_shap_df(full_input):
    import shap
    df = pd.DataFrame([full_input])
    X_proc = prep.transform(df)
    X_df   = pd.DataFrame(X_proc, columns=all_feat_names)
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_df)
    if isinstance(sv, list): sv = sv[1]
    orig = {}
    for feat, val in zip(all_feat_names, sv[0]):
        base = next((cf for cf in cat_features if feat.startswith(f"{cf}_")), feat)
        orig[base] = orig.get(base, 0.0) + val
    res = pd.DataFrame({"Feature": orig.keys(), "Value": orig.values()})
    return res.sort_values("Value", ascending=True).tail(8)

# ── SIDEBAR ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2103/2103633.png", width=80)
    st.title("Customer Profile")
    st.markdown("Adjust parameters to simulate a customer.")

    with st.expander("💳 Billing & Contract", expanded=True):
        contract  = st.selectbox("Contract Type", ["Month-to-month","One year","Two year"])
        tenure    = st.slider("Tenure (months)", 0, 72, 12)
        monthly   = st.number_input("Monthly Charges ($)", 18.0, 120.0, 70.0)
        payment   = st.selectbox("Payment Method", ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
        paperless = st.radio("Paperless Billing", ["Yes","No"], horizontal=True)

    with st.expander("🌐 Services"):
        internet  = st.selectbox("Internet Service", ["Fiber optic","DSL","No"])
        security  = st.selectbox("Online Security", ["No","Yes","No internet service"])
        tech      = st.selectbox("Tech Support", ["No","Yes","No internet service"])
        stream_tv = st.selectbox("Streaming TV", ["No","Yes","No internet service"])
        phone     = st.radio("Phone Service", ["Yes","No"], horizontal=True)

    with st.expander("👤 Demographics"):
        senior     = st.radio("Senior Citizen", ["No","Yes"], horizontal=True)
        partner    = st.radio("Has Partner",    ["Yes","No"], horizontal=True)
        dependents = st.radio("Has Dependents", ["No","Yes"], horizontal=True)
        gender     = st.selectbox("Gender", ["Male","Female"])

    st.markdown("---")
    predict_btn = st.button("📡 Run Churn Analysis", use_container_width=True, type="primary")

# ── HEADER ─────────────────────────────────────────────────────────────────────
st.markdown("## 📡 Churn Prediction Dashboard")
st.write("University of Texas at Arlington · DATA 4382 Capstone II · Saminas Kebebe · XGBoost + SMOTE-ENN + Isotonic Calibration")
st.markdown("---")

# ── WELCOME STATE ──────────────────────────────────────────────────────────────
if not predict_btn:

    st.info("👈 Configure a customer in the sidebar and click **Run Churn Analysis**.")
    st.markdown("<br>", unsafe_allow_html=True)

    # Metrics as a scorecard table — two columns, label left, value+bar right
    st.markdown("""
<div style="background:white; border-radius:12px; border:1px solid #E2E8F0;
            box-shadow:0 2px 6px rgba(0,0,0,0.04); overflow:hidden; margin-bottom:4px;">
<div style="background:#F8FAFC; border-bottom:1px solid #E2E8F0; padding:10px 28px;">
<span style="font-size:0.7rem; font-weight:700; color:#64748B; letter-spacing:2px; text-transform:uppercase;">
Model Scorecard — XGBoost + SMOTE-ENN + Isotonic Calibration
</span>
</div>
<div style="display:grid; grid-template-columns:1fr 1fr; gap:0;">
<div style="padding:16px 28px; border-bottom:1px solid #F1F5F9; border-right:1px solid #F1F5F9;">
<div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:6px;">
<span style="font-size:0.78rem; color:#475569; font-weight:600;">ROC-AUC</span>
<span style="font-size:1.5rem; font-weight:900; color:#0891B2; letter-spacing:-0.5px;">0.839</span>
</div>
<div style="background:#E0F2FE; border-radius:6px; height:8px; overflow:hidden;">
<div style="width:83.9%; height:100%; background:linear-gradient(90deg,#0891B2,#38BDF8); border-radius:6px;"></div>
</div>
<div style="font-size:0.71rem; color:#94A3B8; margin-top:5px;">Ranks churners above non-churners 83.9% of the time · threshold-independent</div>
</div>
<div style="padding:16px 28px; border-bottom:1px solid #F1F5F9;">
<div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:6px;">
<span style="font-size:0.78rem; color:#475569; font-weight:600;">Recall</span>
<span style="font-size:1.5rem; font-weight:900; color:#059669; letter-spacing:-0.5px;">89.6%</span>
</div>
<div style="background:#DCFCE7; border-radius:6px; height:8px; overflow:hidden;">
<div style="width:89.6%; height:100%; background:linear-gradient(90deg,#059669,#34D399); border-radius:6px;"></div>
</div>
<div style="font-size:0.71rem; color:#94A3B8; margin-top:5px;">Correctly identifies 89.6% of all customers who will churn · key business metric</div>
</div>
<div style="padding:16px 28px; border-right:1px solid #F1F5F9;">
<div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:6px;">
<span style="font-size:0.78rem; color:#475569; font-weight:600;">Decision Threshold</span>
<span style="font-size:1.5rem; font-weight:900; color:#D97706; letter-spacing:-0.5px;">0.143</span>
</div>
<div style="background:#FEF3C7; border-radius:6px; height:8px; overflow:hidden;">
<div style="width:14.3%; height:100%; background:linear-gradient(90deg,#D97706,#FBBF24); border-radius:6px;"></div>
</div>
<div style="font-size:0.71rem; color:#94A3B8; margin-top:5px;">Cost-justified · 5:1 FN:FP ratio · Verbeke et al. (2012) · not arbitrary</div>
</div>
<div style="padding:16px 28px;">
<div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:6px;">
<span style="font-size:0.78rem; color:#475569; font-weight:600;">F2-Score</span>
<span style="font-size:1.5rem; font-weight:900; color:#7C3AED; letter-spacing:-0.5px;">0.759</span>
</div>
<div style="background:#EDE9FE; border-radius:6px; height:8px; overflow:hidden;">
<div style="width:75.9%; height:100%; background:linear-gradient(90deg,#7C3AED,#A78BFA); border-radius:6px;"></div>
</div>
<div style="font-size:0.71rem; color:#94A3B8; margin-top:5px;">Recall-weighted · false negatives penalised 2× more than false positives</div>
</div>
</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    tcol, dcol = st.columns(2, gap="large")

    with tcol:
        st.markdown("##### Risk Tier Guide")
        for label, rng, color, bg, border, desc in [
            ("🚨 CRITICAL", "≥ 70%",    "#DC2626","#FEF2F2","#FCA5A5","Immediate personal call within 24 hours"),
            ("⚠️  HIGH",    "50 – 70%", "#D97706","#FFFBEB","#FDE68A","Schedule outreach within 5 business days"),
            ("ℹ️  MEDIUM",  "30 – 50%", "#0891B2","#F0F9FF","#BAE6FD","Include in email / SMS campaign this month"),
            ("✅  LOW",     "< 30%",    "#059669","#F0FDF4","#86EFAC","No active intervention — monitor only"),
        ]:
            st.markdown(f"""<div style="background:{bg}; border:1px solid {border}; border-radius:8px; padding:12px 16px; margin-bottom:8px;"><span style="font-weight:800; color:{color}; font-size:0.9rem;">{label}</span><span style="font-size:0.78rem; color:{color}; font-weight:600; margin-left:8px;">{rng}</span><div style="font-size:0.82rem; color:#374151; margin-top:4px;">{desc}</div></div>""", unsafe_allow_html=True)

    with dcol:
        st.markdown("##### Dataset & Model Facts")
        for label, value in [
            ("Dataset",           "IBM Telco Customer Churn"),
            ("Customers",         "7,043"),
            ("Overall churn rate","26.5%"),
            ("Features",          "26 (20 raw + 6 engineered)"),
            ("Algorithm",         "XGBoost (Optuna-tuned)"),
            ("Resampling",        "SMOTE-ENN"),
            ("Calibration",       "Isotonic Regression"),
            ("Train / Val / Test","65% / 15% / 20%"),
            ("Strongest signal",  "Month-to-month contract"),
        ]:
            st.markdown(f"""<div style="display:flex; justify-content:space-between; padding:8px 4px; border-bottom:1px solid #F1F5F9; font-size:0.85rem;"><span style="color:#64748B;">{label}</span><span style="color:#1E293B; font-weight:600;">{value}</span></div>""", unsafe_allow_html=True)

        st.markdown("""<div style="background:#FFFBEB; border:1px solid #FDE68A; border-radius:8px; padding:10px 14px; margin-top:12px; font-size:0.75rem; color:#78350F;">⚠️ <strong>Limitation:</strong> Billing data only. Non-price churn (relocation, service issues) is not detectable. Retrain if churn rate shifts more than 5 percentage points.</div>""", unsafe_allow_html=True)

# ── PREDICTION RESULTS ─────────────────────────────────────────────────────────
else:
    raw_data = {
        "gender": gender, "SeniorCitizen": 1 if senior=="Yes" else 0,
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": "No", "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": tech, "StreamingTV": stream_tv, "StreamingMovies": "No",
        "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": monthly * tenure,
    }
    full  = engineer_features(raw_data)
    prob  = float(model.predict_proba(pd.DataFrame([full]))[:, 1][0])
    tier  = get_tier(prob)
    t_cfg = TIERS[tier]

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown(f"""<div class="metric-card" style="text-align:center;"><p style="color:#64748B; font-weight:600; text-transform:uppercase; font-size:0.75rem; margin-bottom:8px; letter-spacing:1.5px;">Churn Probability</p><div class="prob-val" style="color:{t_cfg['color']};">{prob:.0%}</div><div style="margin-top:16px; padding:10px 14px; background:{t_cfg['bg']}; border-radius:8px; border:1.5px solid {t_cfg['color']}; color:{t_cfg['color']}; font-weight:800; font-size:0.95rem; text-align:center;">{t_cfg['icon']} RISK TIER: {tier}</div><div style="margin-top:10px; font-size:0.75rem; color:#94A3B8;">Threshold: 14.3% &nbsp;·&nbsp; XGBoost + SMOTE-ENN</div></div>""", unsafe_allow_html=True)

    with col2:
        st.markdown(f"""<div class="metric-card"><p style="color:#64748B; font-weight:600; text-transform:uppercase; font-size:0.75rem; margin-bottom:10px; letter-spacing:1.5px;">Recommended Action</p><div style="font-size:1.5rem; font-weight:800; color:#1E293B; margin-bottom:8px;">{t_cfg['action']}</div><div style="font-size:0.9rem; color:#475569; line-height:1.6;">{t_cfg['detail']}</div></div>""", unsafe_allow_html=True)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("💡 Why are they churning?")
        shap_df = get_shap_df(full)
        max_abs = shap_df["Value"].abs().max()
        fig_shap = px.bar(
            shap_df, x="Value", y="Feature", orientation="h",
            color="Value",
            color_continuous_scale=["#0D9488","#F1F5F9","#EF4444"],
            range_color=[-max_abs, max_abs],
            template="simple_white", height=380,
        )
        fig_shap.update_layout(
            showlegend=False, coloraxis_showscale=False,
            margin=dict(l=10,r=10,t=10,b=10),
            yaxis_title="", xaxis_title="SHAP contribution",
        )
        fig_shap.add_vline(x=0, line_color="#94A3B8", line_width=1)
        st.plotly_chart(fig_shap, use_container_width=True)

    with col4:
        st.subheader("📊 Engineered Features")

        eng_rows = [
            ("Charges / Tenure",    f"${full['charges_per_tenure']:.2f}", "High ratio" if full["charges_per_tenure"]>10 else "Normal", "#DC2626" if full["charges_per_tenure"]>10 else "#059669"),
            ("New Customer (≤6 mo)","Yes" if full["is_new_customer"] else "No", "At-risk window" if full["is_new_customer"] else "Established", "#DC2626" if full["is_new_customer"] else "#059669"),
            ("No Support Services", "Yes" if full["no_support_services"] else "No", "Low stickiness" if full["no_support_services"] else "Protected", "#DC2626" if full["no_support_services"] else "#059669"),
            ("High Value at Risk",  "Yes" if full["high_value_at_risk"] else "No", "Priority target" if full["high_value_at_risk"] else "OK", "#DC2626" if full["high_value_at_risk"] else "#059669"),
            ("Total Services",      f"{full['total_services']} / 6", "Bundled" if full["total_services"]>=4 else "Low bundle", "#059669" if full["total_services"]>=4 else "#D97706"),
            ("Fiber + No Security", "Yes" if full["fiber_no_security"] else "No", "Risk combo" if full["fiber_no_security"] else "OK", "#DC2626" if full["fiber_no_security"] else "#059669"),
        ]

        st.markdown("""<div style="display:grid; grid-template-columns:1fr 80px 120px; padding:6px 10px; background:#F8FAFC; border-radius:6px; margin-bottom:2px;"><span style="font-size:0.7rem; font-weight:700; color:#64748B; letter-spacing:1.5px; text-transform:uppercase;">Feature</span><span style="font-size:0.7rem; font-weight:700; color:#64748B; letter-spacing:1.5px; text-transform:uppercase;">Value</span><span style="font-size:0.7rem; font-weight:700; color:#64748B; letter-spacing:1.5px; text-transform:uppercase;">Signal</span></div>""", unsafe_allow_html=True)

        for feat, val, signal, sig_color in eng_rows:
            st.markdown(f"""<div style="display:grid; grid-template-columns:1fr 80px 120px; padding:10px 10px; border-top:1px solid #F1F5F9; align-items:center;"><span style="font-size:0.85rem; color:#374151;">{feat}</span><span style="font-size:0.85rem; font-weight:700; color:#1E293B;">{val}</span><span style="font-size:0.82rem; font-weight:600; color:{sig_color};">{signal}</span></div>""", unsafe_allow_html=True)

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=prob*100,
            number={"suffix":"%","font":{"size":28,"color":t_cfg["color"]}},
            domain={"x":[0,1],"y":[0,1]},
            title={"text":"Risk Score","font":{"size":14,"color":"#64748B"}},
            gauge={
                "axis":{"range":[0,100],"tickwidth":1,"tickcolor":"#94A3B8"},
                "bar":{"color":t_cfg["color"],"thickness":0.25},
                "bgcolor":"white",
                "steps":[
                    {"range":[0,30], "color":"#DCFCE7"},
                    {"range":[30,50],"color":"#DBEAFE"},
                    {"range":[50,70],"color":"#FEF3C7"},
                    {"range":[70,100],"color":"#FEE2E2"},
                ],
            },
        ))
        fig_gauge.update_layout(height=210, margin=dict(l=20,r=20,t=40,b=0), paper_bgcolor="white")
        st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("""<div style="background:#F1F5F9; padding:14px 18px; border-radius:8px; font-size:0.8rem; color:#64748B; margin-top:8px;"><strong>Model Note:</strong> XGBoost calibrated with Isotonic Regression. SHAP values show each feature's log-odds contribution. Threshold 0.143 is cost-justified using a 5:1 FN:FP ratio (Verbeke et al. 2012). This tool uses billing data only — non-price churn is not detectable.</div>""", unsafe_allow_html=True)
