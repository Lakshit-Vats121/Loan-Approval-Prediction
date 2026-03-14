import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Approval System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .main { background-color: #f8f7f4; }

    .stApp { background-color: #f8f7f4; }

    /* Header */
    .hero {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 20px;
        padding: 40px 50px;
        margin-bottom: 32px;
        color: white;
        position: relative;
        overflow: hidden;
    }
    .hero::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -10%;
        width: 400px;
        height: 400px;
        background: radial-gradient(circle, rgba(99,179,237,0.15) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero h1 {
        font-family: 'DM Serif Display', serif;
        font-size: 2.4rem;
        margin: 0 0 8px 0;
        color: white;
    }
    .hero p { color: #a0aec0; margin: 0; font-size: 1rem; }

    /* Section Cards */
    .section-card {
        background: white;
        border-radius: 16px;
        padding: 28px;
        margin-bottom: 24px;
        border: 1px solid #e8e5df;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    .section-title {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #718096;
        margin-bottom: 18px;
        padding-bottom: 12px;
        border-bottom: 1px solid #f0ede8;
    }

    /* Result Cards */
    .result-approved {
        background: linear-gradient(135deg, #f0fff4, #c6f6d5);
        border: 2px solid #68d391;
        border-radius: 16px;
        padding: 32px;
        text-align: center;
    }
    .result-rejected {
        background: linear-gradient(135deg, #fff5f5, #fed7d7);
        border: 2px solid #fc8181;
        border-radius: 16px;
        padding: 32px;
        text-align: center;
    }
    .result-title {
        font-family: 'DM Serif Display', serif;
        font-size: 2rem;
        margin: 8px 0 4px 0;
    }
    .result-subtitle { color: #718096; font-size: 0.9rem; margin: 0; }

    /* Probability Bar */
    .prob-bar-container {
        background: #edf2f7;
        border-radius: 50px;
        height: 12px;
        margin: 12px 0;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 50px;
        transition: width 1s ease;
    }

    /* Metric Pills */
    .metric-pill {
        display: inline-block;
        background: #edf2f7;
        border-radius: 8px;
        padding: 8px 16px;
        font-size: 0.85rem;
        color: #4a5568;
        margin: 4px;
    }
    .metric-pill strong { color: #1a202c; }

    /* Info box */
    .info-box {
        background: #ebf8ff;
        border-left: 4px solid #4299e1;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px;
        margin: 16px 0;
        font-size: 0.88rem;
        color: #2c5282;
    }

    /* Override Streamlit button */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #1a1a2e, #0f3460);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 16px;
        font-size: 1.05rem;
        font-weight: 600;
        font-family: 'DM Sans', sans-serif;
        cursor: pointer;
        transition: all 0.2s;
        letter-spacing: 0.02em;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #0f3460, #533483);
        box-shadow: 0 8px 25px rgba(15,52,96,0.35);
        transform: translateY(-1px);
    }

    /* Input labels */
    label { font-weight: 500 !important; font-size: 0.9rem !important; color: #2d3748 !important; }

    /* Hide streamlit header/footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Divider */
    hr { border-color: #e8e5df; }

    /* Factor list */
    .factor-item {
        display: flex;
        align-items: center;
        padding: 10px 0;
        border-bottom: 1px solid #f0ede8;
        font-size: 0.88rem;
        color: #4a5568;
    }
    .factor-dot {
        width: 8px; height: 8px;
        border-radius: 50%;
        margin-right: 12px;
        flex-shrink: 0;
    }
</style>
""", unsafe_allow_html=True)

# ─── Load Model Artifacts ────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model      = joblib.load("loan_model.pkl")
        scaler     = joblib.load("scaler.pkl")
        ohe        = joblib.load("ohe_encoder.pkl")
        le         = joblib.load("label_encoder.pkl")
        train_cols = joblib.load("columns.pkl")
        return model, scaler, ohe, le, train_cols
    except Exception as e:
        return None, None, None, None, None

model, scaler, ohe, le, train_cols = load_model()

if model is None:
    st.error("⚠️ Model files not found. Please run `Loan_Application.py` first to train and save the model.")
    st.info("Run: `python Loan_Application.py`")
    st.stop()

# ─── Hero Header ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🏦 Loan Approval System</h1>
    <p>AI-powered credit decision engine · Naive Bayes Classifier · ~1000 training samples</p>
</div>
""", unsafe_allow_html=True)

# ─── Layout: Form | Result ────────────────────────────────────────────────────
left_col, right_col = st.columns([3, 2], gap="large")

with left_col:

    # — Financial Profile ——————————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">💰 Financial Profile</div>', unsafe_allow_html=True)

    f1, f2 = st.columns(2)
    with f1:
        income = st.number_input("Applicant Income (₹)", min_value=0, value=15000, step=500,
                                  help="Monthly take-home income of primary applicant")
        credit = st.slider("Credit Score", min_value=300, max_value=900, value=720,
                            help="CIBIL/Credit score (300–900)")
    with f2:
        loan_amount = st.number_input("Loan Amount Requested (₹)", min_value=0, value=15000, step=1000)
        dti = st.slider("DTI Ratio", min_value=0.0, max_value=1.0, value=0.3, step=0.01,
                         help="Debt-to-Income ratio (0 = no debt, 1 = all income goes to debt)")

    f3, f4 = st.columns(2)
    with f3:
        savings    = st.number_input("Savings (₹)", min_value=0, value=10000, step=1000)
        collateral = st.number_input("Collateral Value (₹)", min_value=0, value=20000, step=1000)
    with f4:
        co_income     = st.number_input("Co-applicant Income (₹)", min_value=0, value=5000, step=500)
        existing_loans = st.number_input("Existing Loans Count", min_value=0, max_value=10, value=1)

    st.markdown('</div>', unsafe_allow_html=True)

    # — Personal Details ——————————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">👤 Personal Details</div>', unsafe_allow_html=True)

    p1, p2, p3 = st.columns(3)
    with p1:
        age        = st.number_input("Age", min_value=18, max_value=80, value=35)
        education  = st.selectbox("Education", ["Graduate", "Not Graduate"])
    with p2:
        gender     = st.selectbox("Gender", ["Male", "Female"])
        marital    = st.selectbox("Marital Status", ["Married", "Single"])
    with p3:
        dependents = st.number_input("Dependents", min_value=0, max_value=10, value=1)
        employment = st.selectbox("Employment Status", ["Salaried", "Self-employed", "Unemployed", "Contract"])

    st.markdown('</div>', unsafe_allow_html=True)

    # — Loan Details ——————————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📋 Loan Details</div>', unsafe_allow_html=True)

    l1, l2, l3 = st.columns(3)
    with l1:
        loan_purpose  = st.selectbox("Loan Purpose", ["Personal", "Education", "Home", "Business", "Car"])
    with l2:
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
    with l3:
        employer_cat  = st.selectbox("Employer Category", ["Private", "Government", "Software", "MNC", "Business", "Unemployed"])

    loan_term = st.select_slider("Loan Term (months)", options=[12, 24, 36, 48, 60, 72, 84], value=60)

    st.markdown('</div>', unsafe_allow_html=True)

    # ─── Predict Button ──────────────────────────────────────
    predict_clicked = st.button("🔍 Analyse & Predict Loan Approval")

# ─── Right Column: Results ────────────────────────────────────────────────────
with right_col:

    # — About the Model ——————————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🤖 About This Model</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="factor-item">
        <div class="factor-dot" style="background:#4299e1;"></div>
        <span><strong>Algorithm:</strong> Gaussian Naive Bayes (best precision)</span>
    </div>
    <div class="factor-item">
        <div class="factor-dot" style="background:#48bb78;"></div>
        <span><strong>Training data:</strong> ~800 applicant records</span>
    </div>
    <div class="factor-item">
        <div class="factor-dot" style="background:#ed8936;"></div>
        <span><strong>Features used:</strong> DTI², CreditScore², income, savings + encoded categories</span>
    </div>
    <div class="factor-item">
        <div class="factor-dot" style="background:#9f7aea;"></div>
        <span><strong>Preprocessing:</strong> Mean imputation + StandardScaler</span>
    </div>
    <div class="factor-item" style="border:none;">
        <div class="factor-dot" style="background:#fc8181;"></div>
        <span><strong>Compared against:</strong> Logistic Regression, KNN</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # — Key Risk Factors ——————————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">⚖️ Key Decision Factors</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="factor-item">
        <div class="factor-dot" style="background:#fc8181;"></div>
        <span>Credit Score (higher = better)</span>
    </div>
    <div class="factor-item">
        <div class="factor-dot" style="background:#fc8181;"></div>
        <span>DTI Ratio (lower = better, ideally &lt; 0.4)</span>
    </div>
    <div class="factor-item">
        <div class="factor-dot" style="background:#f6ad55;"></div>
        <span>Income vs Loan Amount ratio</span>
    </div>
    <div class="factor-item">
        <div class="factor-dot" style="background:#f6ad55;"></div>
        <span>Collateral value</span>
    </div>
    <div class="factor-item" style="border:none;">
        <div class="factor-dot" style="background:#68d391;"></div>
        <span>Employment stability</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ─── Prediction Result ────────────────────────────────────
    if predict_clicked:

        # Build raw input DataFrame
        raw_input = pd.DataFrame({
            "Applicant_Income":   [income],
            "Coapplicant_Income": [co_income],
            "Employment_Status":  [employment],
            "Age":                [age],
            "Marital_Status":     [marital],
            "Dependents":         [dependents],
            "Credit_Score":       [credit],
            "Existing_Loans":     [existing_loans],
            "DTI_Ratio":          [dti],
            "Savings":            [savings],
            "Collateral_Value":   [collateral],
            "Loan_Amount":        [loan_amount],
            "Loan_Term":          [loan_term],
            "Loan_Purpose":       [loan_purpose],
            "Property_Area":      [property_area],
            "Education_Level":    [education],
            "Gender":             [gender],
            "Employer_Category":  [employer_cat],
        })

        # Step A: Label encode Education
        try:
            raw_input["Education_Level"] = le.transform(raw_input["Education_Level"])
        except Exception:
            raw_input["Education_Level"] = 1 if education == "Graduate" else 0

        # Step B: Feature engineering (squared terms)
        raw_input["DTI_Ratio_sq"]    = raw_input["DTI_Ratio"] ** 2
        raw_input["Credit_Score_sq"] = raw_input["Credit_Score"] ** 2

        # Step C: One-hot encode categoricals
        cat_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose",
                    "Property_Area", "Gender", "Employer_Category"]
        encoded_vals = ohe.transform(raw_input[cat_cols])
        encoded_df   = pd.DataFrame(encoded_vals,
                                    columns=ohe.get_feature_names_out(cat_cols),
                                    index=raw_input.index)

        # Step D: Assemble & drop originals
        final_df = pd.concat([raw_input.drop(columns=cat_cols), encoded_df], axis=1)
        final_df = final_df.drop(columns=["Credit_Score", "DTI_Ratio"], errors="ignore")

        # Step E: Align columns with training schema
        final_df = final_df.reindex(columns=train_cols, fill_value=0)

        # Step F: Scale and predict
        scaled_data = scaler.transform(final_df)
        prediction  = model.predict(scaled_data)[0]
        proba       = model.predict_proba(scaled_data)[0]
        approval_prob = proba[1]
        reject_prob   = proba[0]

        # ── Display Result ──
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">📊 Prediction Result</div>', unsafe_allow_html=True)

        if prediction == 1:
            st.markdown(f"""
            <div class="result-approved">
                <div style="font-size:2.5rem;">✅</div>
                <div class="result-title" style="color:#276749;">Loan Approved</div>
                <p class="result-subtitle">Application meets credit criteria</p>
            </div>
            """, unsafe_allow_html=True)
            bar_color = "#48bb78"
        else:
            st.markdown(f"""
            <div class="result-rejected">
                <div style="font-size:2.5rem;">❌</div>
                <div class="result-title" style="color:#c53030;">Loan Rejected</div>
                <p class="result-subtitle">Application does not meet criteria</p>
            </div>
            """, unsafe_allow_html=True)
            bar_color = "#fc8181"

        # Probability bar
        st.markdown(f"""
        <div style="margin-top:20px;">
            <div style="display:flex; justify-content:space-between; font-size:0.82rem; color:#718096; margin-bottom:4px;">
                <span>Rejection probability</span>
                <span>Approval probability</span>
            </div>
            <div class="prob-bar-container">
                <div class="prob-bar-fill" style="width:{approval_prob*100:.1f}%; background:{bar_color};"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.9rem; font-weight:600; color:#2d3748;">
                <span>{reject_prob*100:.1f}%</span>
                <span>{approval_prob*100:.1f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Quick snapshot metrics
        st.markdown("""<div style="margin-top:18px; font-size:0.78rem; color:#718096; font-weight:600; letter-spacing:0.08em; text-transform:uppercase;">Input Snapshot</div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div style="margin-top:8px;">
            <span class="metric-pill">Credit <strong>{credit}</strong></span>
            <span class="metric-pill">DTI <strong>{dti:.0%}</strong></span>
            <span class="metric-pill">Income <strong>₹{income:,}</strong></span>
            <span class="metric-pill">Loan <strong>₹{loan_amount:,}</strong></span>
        </div>
        """, unsafe_allow_html=True)

        # DTI advisory
        if dti > 0.5:
            st.markdown('<div class="info-box" style="margin-top:14px;">⚠️ DTI ratio above 50% is a strong rejection signal. Consider reducing existing debts.</div>', unsafe_allow_html=True)
        if credit < 600:
            st.markdown('<div class="info-box" style="background:#fff5f5; border-color:#fc8181; color:#742a2a; margin-top:6px;">⚠️ Credit score below 600 significantly reduces approval chances.</div>', unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.markdown('<div class="section-card" style="text-align:center; padding:40px 28px;">', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:3rem; margin-bottom:12px;">📝</div>
        <div style="font-family:'DM Serif Display', serif; font-size:1.3rem; color:#1a202c; margin-bottom:8px;">Ready to Analyse</div>
        <p style="color:#a0aec0; font-size:0.9rem; margin:0;">Fill in the applicant details on the left and click <strong>Analyse & Predict</strong></p>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)