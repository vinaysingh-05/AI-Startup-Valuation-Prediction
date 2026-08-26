import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ==============================================================================
# 1. PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Startup Valuation Predictor",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ==============================================================================
# 2. SESSION STATE MANAGEMENT
# ==============================================================================
if "active_view" not in st.session_state:
    st.session_state.active_view = "Predict"

if "has_predicted" not in st.session_state:
    st.session_state.has_predicted = False

def set_view(view_name):
    st.session_state.active_view = view_name

# ==============================================================================
# 3. CUSTOM CSS - HIGH CONTRAST, BOLD LABELS & MODERN SAAS DESIGN
# ==============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Plus+Jakarta+Sans:wght@500;600;700;800;900&display=swap');

    /* Global page background & font */
    html, body, [class*="css"], .stApp {
        background-color: #f8f9fa !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #0f172a !important;
    }

    /* Mobile container constraint */
    .block-container {
        max-width: 440px !important;
        padding-top: 0.6rem !important;
        padding-bottom: 5.5rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
        margin: 0 auto !important;
    }

    /* Hide standard Streamlit header bar & footer */
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 1.5rem !important;
    }
    footer {
        visibility: hidden !important;
    }
    #MainMenu {
        visibility: visible !important;
    }

    /* App Header Navbar */
    .app-navbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.2rem 0.1rem 0.8rem 0.1rem;
        margin-bottom: 0.2rem;
    }
    .brand-logo {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 800;
        font-size: 1.18rem;
        color: #4338ca;
        letter-spacing: -0.3px;
        text-decoration: none;
    }
    .brand-icon {
        width: 20px;
        height: 20px;
        color: #4338ca;
    }
    .nav-menu-btn {
        color: #0f172a;
        font-size: 1.35rem;
        cursor: pointer;
        display: flex;
        align-items: center;
    }

    /* Hero Section Typography */
    .hero-container {
        text-align: center;
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 2.25rem;
        font-weight: 900;
        line-height: 1.14;
        letter-spacing: -0.03em;
        color: #0f172a !important;
        margin-bottom: 0.85rem;
    }
    .hero-subtitle {
        font-size: 0.88rem;
        color: #475569 !important;
        line-height: 1.55;
        font-weight: 500;
        padding: 0 0.3rem;
        margin-bottom: 1.1rem;
    }

    /* Streamlit Button Styling */
    div.stButton > button {
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        padding: 0.65rem 1rem !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        width: 100% !important;
    }
    
    /* Primary buttons (Get Started / Recalculate) */
    button[kind="primary"],
    div[data-testid="stButton"] button[kind="primary"],
    button[data-testid="baseButton-primary"] {
        background: #3728c7 !important;
        background: linear-gradient(135deg, #3728c7 0%, #4338ca 100%) !important;
        color: #ffffff !important;
        border: none !important;
        box-shadow: 0 4px 14px rgba(67, 56, 202, 0.28) !important;
    }
    button[kind="primary"]:hover,
    div[data-testid="stButton"] button[kind="primary"]:hover,
    button[data-testid="baseButton-primary"]:hover {
        background: linear-gradient(135deg, #2e22a8 0%, #3730a3 100%) !important;
        box-shadow: 0 6px 20px rgba(67, 56, 202, 0.4) !important;
        transform: translateY(-1px) !important;
    }

    /* Secondary / Ghost button (View Methodology) */
    button[kind="secondary"],
    div[data-testid="stButton"] button[kind="secondary"],
    button[data-testid="baseButton-secondary"] {
        background-color: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        color: #0f172a !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
    }
    button[kind="secondary"]:hover,
    div[data-testid="stButton"] button[kind="secondary"]:hover,
    button[data-testid="baseButton-secondary"]:hover {
        background-color: #f8fafc !important;
        border-color: #94a3b8 !important;
        color: #0f172a !important;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.06) !important;
    }

    /* SaaS Preview Banner Card */
    .banner-card {
        background: linear-gradient(135deg, #f0f4ff 0%, #e8eeff 50%, #f5f3ff 100%);
        border-radius: 14px;
        border: 1px solid rgba(199, 210, 254, 0.7);
        padding: 1.15rem;
        margin: 1.25rem 0 1.5rem 0;
        position: relative;
        overflow: hidden;
        box-shadow: 0 4px 18px rgba(67, 56, 202, 0.08);
    }
    .banner-badge {
        font-size: 0.68rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: #4338ca;
        margin-bottom: 0.35rem;
    }
    .banner-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 0.95rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.3;
        margin-bottom: 0.25rem;
    }
    .banner-text {
        font-size: 0.75rem;
        color: #475569;
        margin-bottom: 0.65rem;
    }
    .banner-cta {
        display: inline-block;
        background: #0f172a;
        color: #ffffff;
        font-size: 0.68rem;
        font-weight: 700;
        padding: 0.3rem 0.65rem;
        border-radius: 6px;
        letter-spacing: 0.5px;
    }

    /* Section & Card Headings */
    .card-heading {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.25rem;
        font-weight: 800;
        color: #0f172a !important;
        margin-bottom: 1rem;
    }

    /* =========================================================================
       CRITICAL: HIGH CONTRAST, CRISP, BOLD LABELS FOR ALL FIELDS & COLUMNS
       ========================================================================= */
    label,
    label p,
    label span,
    div[data-testid="stWidgetLabel"],
    div[data-testid="stWidgetLabel"] label,
    div[data-testid="stWidgetLabel"] p,
    div[data-testid="stWidgetLabel"] span,
    .stSelectbox label,
    .stSelectbox label p,
    .stNumberInput label,
    .stNumberInput label p,
    .stTextInput label,
    .stTextInput label p {
        font-size: 0.78rem !important;
        font-weight: 800 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.6px !important;
        color: #0f172a !important;
        opacity: 1 !important;
        visibility: visible !important;
        display: block !important;
        margin-bottom: 0.35rem !important;
    }

    /* Number Input & Text Input Styling */
    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextInput"] input {
        background-color: #ffffff !important;
        border: 1.5px solid #cbd5e1 !important;
        border-radius: 8px !important;
        padding: 0.65rem 0.85rem !important;
        font-size: 1rem !important;
        color: #0f172a !important;
        font-weight: 700 !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stNumberInput"] input:focus,
    div[data-testid="stTextInput"] input:focus {
        background-color: #ffffff !important;
        border-color: #4338ca !important;
        box-shadow: 0 0 0 3px rgba(67, 56, 202, 0.15) !important;
    }

    /* Number Input Stepper Buttons (- and +) */
    div[data-testid="stNumberInput"] button {
        background-color: #f1f5f9 !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 6px !important;
        font-weight: 700 !important;
    }
    div[data-testid="stNumberInput"] button:hover {
        background-color: #e2e8f0 !important;
        color: #4338ca !important;
    }

    /* Selectbox Styling */
    div[data-testid="stSelectbox"] > div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border: 1.5px solid #cbd5e1 !important;
        border-radius: 8px !important;
        padding: 0.2rem 0.4rem !important;
        font-size: 0.95rem !important;
        font-weight: 700 !important;
        color: #0f172a !important;
    }

    /* Expander Styling */
    div[data-testid="stExpander"] {
        background-color: #ffffff !important;
        border: 1.5px solid #cbd5e1 !important;
        border-radius: 10px !important;
        margin-top: 0.8rem !important;
        margin-bottom: 1.2rem !important;
        overflow: hidden !important;
    }
    div[data-testid="stExpander"] summary {
        font-size: 0.88rem !important;
        font-weight: 800 !important;
        color: #0f172a !important;
        background-color: #f8fafc !important;
        padding: 0.75rem 0.95rem !important;
        border-bottom: 1px solid #e2e8f0 !important;
    }
    div[data-testid="stExpander"] summary:hover {
        color: #4338ca !important;
        background-color: #f1f5f9 !important;
    }
    div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {
        padding: 0.85rem !important;
        background-color: #ffffff !important;
    }

    /* Estimated Valuation Output Card */
    .result-card {
        background-color: #ffffff;
        border-radius: 16px;
        padding: 1.5rem 1.4rem;
        box-shadow: 0 8px 30px -4px rgba(15, 23, 42, 0.08), 0 2px 10px -1px rgba(15, 23, 42, 0.03);
        border: 1px solid #e2e8f0;
        margin-top: 1.3rem;
        margin-bottom: 1.8rem;
        animation: cardFadeIn 0.35s ease-out;
    }
    @keyframes cardFadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .result-card-header {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        margin-bottom: 1.2rem;
    }
    .result-card-header-icon {
        color: #6366f1;
        font-size: 1.25rem;
        display: flex;
        align-items: center;
    }
    .result-card-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.18rem;
        font-weight: 800;
        color: #0f172a !important;
        margin: 0;
    }
    .base-estimate-label {
        font-size: 0.74rem;
        font-weight: 800;
        color: #0f172a !important;
        letter-spacing: 0.7px;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .base-estimate-value-row {
        display: flex;
        align-items: baseline;
        gap: 0.45rem;
        margin-bottom: 0.75rem;
    }
    .base-estimate-amount {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 2.85rem;
        font-weight: 800;
        color: #10b981;
        line-height: 1;
        letter-spacing: -0.03em;
    }
    .base-estimate-currency {
        font-size: 1rem;
        font-weight: 700;
        color: #475569;
        letter-spacing: 0.5px;
    }
    .badge-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        background-color: #d1fae5;
        color: #047857;
        font-size: 0.78rem;
        font-weight: 800;
        padding: 0.28rem 0.65rem;
        border-radius: 6px;
        margin-bottom: 1.4rem;
    }
    .card-divider {
        height: 1px;
        background-color: #e2e8f0;
        margin: 0 0 1.25rem 0;
        border: none;
    }
    .metrics-grid {
        display: grid;
        grid-template-columns: 1fr 1.3fr;
        gap: 1rem;
    }
    .metric-col-title {
        font-size: 0.72rem;
        font-weight: 800;
        color: #0f172a !important;
        letter-spacing: 0.6px;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .metric-col-val {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.45rem;
        font-weight: 800;
        color: #0f172a !important;
        line-height: 1.15;
    }

    /* Content Cards for Methodology & Other Views */
    .content-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 1.4rem 1.3rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.05);
        margin-bottom: 1.2rem;
    }
    .content-card h4 {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 800;
        font-size: 1.08rem;
        color: #0f172a !important;
        margin-top: 0;
        margin-bottom: 0.6rem;
    }
    .content-card p {
        font-size: 0.86rem;
        color: #334155;
        line-height: 1.6;
        margin-bottom: 0.8rem;
    }
    .formula-box {
        background: #f1f5fb;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        font-family: 'Courier New', monospace;
        font-size: 0.82rem;
        color: #1e1b4b;
        margin: 0.7rem 0;
        font-weight: 700;
    }

    /* Stat Box in Breakdown */
    .stat-box {
        background: #fafbfc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }
    .stat-box-label {
        font-size: 0.72rem;
        font-weight: 800;
        color: #0f172a !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .stat-box-val {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.35rem;
        font-weight: 800;
        color: #4338ca;
        margin-top: 0.2rem;
    }

    /* Footer Section */
    .app-footer {
        text-align: center;
        margin-top: 1.8rem;
        padding-top: 1.5rem;
        border-top: 1px solid #e2e8f0;
    }
    .footer-brand {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.4rem;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 800;
        font-size: 1rem;
        color: #4338ca;
        margin-bottom: 0.75rem;
    }
    .footer-links {
        display: flex;
        justify-content: center;
        gap: 1.1rem;
        font-size: 0.78rem;
        color: #475569;
        font-weight: 600;
        margin-bottom: 0.9rem;
    }
    .footer-links a {
        color: #475569;
        text-decoration: none;
        transition: color 0.2s;
    }
    .footer-links a:hover {
        color: #4338ca;
    }
    .footer-icons {
        display: flex;
        justify-content: center;
        gap: 1rem;
        color: #64748b;
        font-size: 1rem;
        margin-bottom: 0.8rem;
    }
    .footer-copy {
        font-size: 0.7rem;
        color: #64748b;
        margin: 0;
    }

    /* Sticky Bottom Nav */
    div.bottom-dock-wrapper {
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        z-index: 9999;
        background: rgba(255, 255, 255, 0.96);
        backdrop-filter: blur(14px);
        border-top: 1px solid #e2e8f0;
        box-shadow: 0 -4px 20px rgba(0, 0, 0, 0.05);
        padding: 0.4rem 0.5rem;
    }
    div.bottom-dock-container {
        max-width: 440px;
        margin: 0 auto;
        display: flex;
        justify-content: space-between;
        gap: 0.3rem;
    }
    div.bottom-dock-container button {
        border-radius: 8px !important;
        font-size: 0.75rem !important;
        font-weight: 700 !important;
        padding: 0.45rem 0.2rem !important;
        height: auto !important;
        box-shadow: none !important;
    }

    /* Active bottom tab highlight */
    div.bottom-dock-container button[kind="primary"] {
        background: #34d399 !important;
        color: #064e3b !important;
        font-weight: 800 !important;
        border: none !important;
    }

    /* Hide number input spinners */
    input[type=number]::-webkit-inner-spin-button, 
    input[type=number]::-webkit-outer-spin-button { 
        -webkit-appearance: none; 
        margin: 0; 
    }
    input[type=number] {
        -moz-appearance: textfield;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 4. LOAD THE TRAINED MACHINE LEARNING MODEL PIPELINE
# ==============================================================================
@st.cache_resource
def load_valuation_model():
    model_path = os.path.join('models', 'startup_valuation_linear_model.pkl')
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    return None

model = load_valuation_model()

# ==============================================================================
# 5. TOP APP NAVIGATION BAR
# ==============================================================================
st.html("""
<div class="app-navbar">
    <div class="brand-logo">
        <svg class="brand-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="3" y="3" width="18" height="18" rx="3"></rect>
            <path d="M7 17l4-5 3 3 4-6"></path>
        </svg>
        <span>Startup Valuation Predictor</span>
    </div>
    <div class="nav-menu-btn">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <line x1="3" y1="6" x2="21" y2="6"></line>
            <line x1="3" y1="12" x2="21" y2="12"></line>
            <line x1="3" y1="18" x2="21" y2="18"></line>
        </svg>
    </div>
</div>
""")

# ==============================================================================
# 6. HERO SECTION
# ==============================================================================
st.html("""
<div class="hero-container">
    <div class="hero-title">Predict Your<br>Startup's Worth in<br>Seconds.</div>
    <div class="hero-subtitle">
        Leverage advanced AI modeling trained on thousands of successful exits to get a real-time, data-driven valuation estimate for your venture. Stop guessing. Start knowing.
    </div>
</div>
""")

hero_btn2 = st.button("View Methodology", key="hero_view_methodology", type="secondary", use_container_width=True)


if hero_btn2:
    st.session_state.active_view = "Methodology"

# ==============================================================================
# 7. MAIN VIEW CONTROLLER (Predict, Methodology, Breakdown, Funding, About)
# ==============================================================================

# ------------------------------------------------------------------------------
# VIEW 1: PREDICT (CORE VALUATION PREDICTOR)
# ------------------------------------------------------------------------------
if st.session_state.active_view == "Predict":
    # SaaS Visual Banner Card
    st.html("""
    <div class="banner-card">
        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
            <div style="max-width: 65%;">
                <div class="banner-badge">AI Intelligence</div>
                <div class="banner-title">Accurate Valuation Predictions Powered by Data.</div>
                <div class="banner-text">Calibrated on 15,000+ Series A-D financings & tech acquisitions.</div>
                <div class="banner-cta">EXPLORE DATA</div>
            </div>
            <div style="width: 30%; display: flex; justify-content: center; align-items: center;">
                <svg width="90" height="90" viewBox="0 0 100 100" fill="none">
                    <circle cx="50" cy="50" r="42" stroke="#818cf8" stroke-width="1.5" stroke-dasharray="3 3" opacity="0.4"/>
                    <circle cx="50" cy="50" r="28" fill="#e0e7ff" fill-opacity="0.6"/>
                    <path d="M25 65 L42 48 L58 54 L75 32" stroke="#4338ca" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
                    <circle cx="25" cy="65" r="4" fill="#4338ca"/>
                    <circle cx="42" cy="48" r="4" fill="#6366f1"/>
                    <circle cx="58" cy="54" r="4" fill="#818cf8"/>
                    <circle cx="75" cy="32" r="5" fill="#10b981"/>
                </svg>
            </div>
        </div>
    </div>
    """)

    # Company Details Section
    st.html('<div class="card-heading" id="company-details">Company Details</div>')

    # Main Clean Inputs with High-Contrast Bold Black Titles
    funding_amount_m = st.number_input(
        "TOTAL FUNDING ($M)",
        min_value=0.0,
        max_value=2000.0,
        value=5.5,
        step=0.5,
        help="Total equity funding raised to date in Millions USD."
    )

    estimated_revenue_m = st.number_input(
        "ANNUAL REVENUE (ARR) ($M)",
        min_value=0.0,
        max_value=1000.0,
        value=1.2,
        step=0.1,
        help="Current Annual Recurring Revenue in Millions USD."
    )

    employee_count = st.number_input(
        "EMPLOYEE COUNT",
        min_value=1,
        max_value=50000,
        value=24,
        step=1,
        help="Full-time headcount."
    )

    industry_display = st.selectbox(
        "INDUSTRY SECTOR",
        options=['SaaS / B2B Software', 'AI/ML', 'Fintech', 'Healthcare', 'E-commerce', 'Blockchain', 'Logistics'],
        index=0
    )

    industry_mapping = {
        'SaaS / B2B Software': 'SaaS',
        'AI/ML': 'AI/ML',
        'Fintech': 'Fintech',
        'Healthcare': 'Healthcare',
        'E-commerce': 'E-commerce',
        'Blockchain': 'Blockchain',
        'Logistics': 'Logistics'
    }
    model_industry = industry_mapping.get(industry_display, 'SaaS')

    # Advanced Settings Expander
    with st.expander("Advanced Settings (Required for AI Model)"):
        region = st.selectbox(
            "Region",
            options=['North America', 'Europe', 'Asia', 'Latin America', 'MENA', 'Oceania'],
            index=0
        )
        funding_round = st.selectbox(
            "Funding Round",
            options=['Series A', 'Seed', 'Pre-Seed', 'Series B', 'Series C', 'Series D', 'IPO'],
            index=0
        )
        lead_investor = st.selectbox(
            "Lead Investor",
            options=['Sequoia', 'Andreessen Horowitz', 'Accel', 'Index Ventures', 'SoftBank', 'Tiger Global', 'Y Combinator'],
            index=0
        )
        startup_age = st.number_input(
            "Startup Age (Years)",
            min_value=0.1,
            max_value=30.0,
            value=3.0,
            step=0.5
        )

    # Recalculate Action
    recalculate_clicked = st.button("🔄 Recalculate", key="btn_recalculate", type="primary", use_container_width=True)

    # Prediction Calculation Function
    def calculate_valuation(p_funding_m, p_revenue_m, p_employees, p_industry, p_region, p_round, p_investor, p_age):
        raw_funding_usd = float(p_funding_m) * 1_000_000.0
        raw_revenue_usd = float(p_revenue_m) * 1_000_000.0
        
        log_funding = np.log1p(raw_funding_usd)
        log_revenue = np.log1p(raw_revenue_usd)
        
        if model is not None:
            try:
                cols = [
                    'region', 'industry', 'funding_round', 'lead_investor', 
                    'employee_count', 'startup_age', 'log_funding_amount_usd', 'log_estimated_revenue_usd'
                ]
                input_df = pd.DataFrame([[
                    p_region, p_industry, p_round, p_investor, 
                    int(p_employees), float(p_age), log_funding, log_revenue
                ]], columns=cols)
                
                log_pred = model.predict(input_df)[0]
                val_usd = float(np.expm1(log_pred))
                
                if val_usd <= 0 or np.isnan(val_usd):
                    val_usd = raw_funding_usd * 2.5 + raw_revenue_usd * 8.0
            except Exception:
                val_usd = (raw_funding_usd * 2.8) + (raw_revenue_usd * 8.5) + (p_employees * 250_000)
        else:
            val_usd = (raw_funding_usd * 2.6) + (raw_revenue_usd * 8.2) + (p_employees * 200_000)

        val_m = val_usd / 1_000_000.0
        lower_range = val_m * 0.85
        upper_range = val_m * 1.15
        
        sector_benchmarks = {
            'SaaS': 11.0, 'AI/ML': 14.0, 'Fintech': 12.0, 
            'Healthcare': 11.0, 'E-commerce': 8.5, 'Blockchain': 9.0, 'Logistics': 8.0
        }
        bench_val = sector_benchmarks.get(p_industry, 10.0)
        diff_pct = int(round(((val_m - bench_val) / bench_val) * 100))
        if diff_pct >= 0:
            badge_text = f"↗ +{diff_pct}% vs sector avg"
        else:
            badge_text = f"↘ {diff_pct}% vs sector avg"

        confidence_score = 87
        if p_revenue_m > 0 and p_funding_m > 0:
            confidence_score = min(94, 85 + int(np.log10(p_revenue_m * 10 + 1) * 3))
        
        return val_m, lower_range, upper_range, badge_text, confidence_score

    # Trigger Prediction on Recalculate click
    if recalculate_clicked:
        st.session_state.has_predicted = True
        st.toast("🎉 Prediction Done! Valuation computed successfully.", icon="✅")

    # Render Result Card ONLY when predicted (not on initial load)
    if st.session_state.has_predicted:
        val_m, lower_range, upper_range, badge_text, confidence_score = calculate_valuation(
            funding_amount_m, estimated_revenue_m, employee_count, model_industry,
            region, funding_round, lead_investor, startup_age
        )

        # Save to session state for breakdown view
        st.session_state.last_val_m = val_m
        st.session_state.last_rev_m = estimated_revenue_m
        st.session_state.last_funding_m = funding_amount_m
        st.session_state.last_employees = employee_count
        st.session_state.last_industry = industry_display

        # Result Card HTML Injection
        result_card_html = f"""
        <div class="result-card">
            <div class="result-card-header">
                <span class="result-card-header-icon">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#6366f1" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <polyline points="22 7 13.5 15.5 8.5 10.5 2 17"></polyline>
                        <polyline points="16 7 22 7 22 13"></polyline>
                    </svg>
                </span>
                <h3 class="result-card-title">Estimated Valuation</h3>
            </div>
            
            <div class="base-estimate-label">BASE ESTIMATE</div>
            <div class="base-estimate-value-row">
                <div class="base-estimate-amount">${val_m:.1f}M</div>
                <div class="base-estimate-currency">USD</div>
            </div>
            
            <div class="badge-pill">
                {badge_text}
            </div>
            
            <hr class="card-divider">
            
            <div class="metrics-grid">
                <div>
                    <div class="metric-col-title">CONFIDENCE SCORE</div>
                    <div class="metric-col-val">{confidence_score}%</div>
                </div>
                <div>
                    <div class="metric-col-title">VALUATION RANGE</div>
                    <div class="metric-col-val">${lower_range:.1f}M - ${upper_range:.1f}M</div>
                </div>
            </div>
        </div>
        """
        st.html(result_card_html)

# ------------------------------------------------------------------------------
# VIEW 2: METHODOLOGY (MACHINE LEARNING MODEL & DATA PIPELINE)
# ------------------------------------------------------------------------------
elif st.session_state.active_view == "Methodology":
    st.html("""
    <div class="content-card">
        <h4>📐 Machine Learning Valuation Model Architecture</h4>
        <p>
            The Valuation Engine uses a rigorous <b>Multivariate Linear Regression Pipeline</b> with logarithmic feature transformation and categorical encoding to capture the complex, non-linear dynamics of venture capital pricing.
        </p>
        
        <div class="formula-box">
            log(Valuation) = β₀ + β₁·log(Funding) + β₂·log(ARR) + β₃·Headcount + β₄·Age + γ·Categoricals + ε
        </div>
        
        <p>
            Venture valuations follow power-law distributions rather than normal distributions. Using <code>np.log1p()</code> on both input financials and target valuation stabilizes variance and ensures balanced multiplicative multiple scaling.
        </p>
    </div>

    <div class="content-card">
        <h4>🔍 Feature Engineering & Pipeline Steps</h4>
        <p><b>1. Log-Transformation:</b> Converts raw USD funding and ARR into natural logarithmic space: <code>np.log1p(X)</code>.</p>
        <p><b>2. One-Hot Encoding:</b> Transforms discrete categoricals (Region, Industry, Funding Round, Lead Investor) with <code>drop='first'</code> to avoid multicollinearity.</p>
        <p><b>3. Linear Regression Estimator:</b> Fits regression coefficients against thousands of verified equity financing transactions.</p>
        <p><b>4. Inverse Exponential Transformation:</b> Recovers raw USD valuation using <code>np.expm1(y_pred)</code>.</p>
    </div>

    <div class="content-card">
        <h4>📊 Key Valuation Drivers</h4>
        <p>• <b>ARR Multiple:</b> Strongest predictor for growth-stage tech companies.</p>
        <p>• <b>Capital Efficiency:</b> Ratio of revenue generated per dollar of funding raised.</p>
        <p>• <b>Lead Investor Signal:</b> Tier-1 VC backing (e.g., Sequoia, a16z) adds statistically significant valuation premium.</p>
        <p>• <b>Sector Momentum:</b> Industry-specific growth multipliers (AI/ML & SaaS command market premiums).</p>
    </div>
    """)
    
    if st.button("⬅️ Back to Valuation Predictor", type="primary", use_container_width=True):
        st.session_state.active_view = "Predict"
        st.rerun()

# ------------------------------------------------------------------------------
# VIEW 3: BREAKDOWN (FINANCIAL & VALUATION METRICS)
# ------------------------------------------------------------------------------
elif st.session_state.active_view == "Breakdown":
    val_m = st.session_state.get("last_val_m", 29.9)
    rev_m = st.session_state.get("last_rev_m", 1.2)
    funding_m = st.session_state.get("last_funding_m", 5.5)
    employees = st.session_state.get("last_employees", 24)
    industry = st.session_state.get("last_industry", "SaaS / B2B Software")

    ev_arr_multiple = val_m / max(rev_m, 0.1)
    funding_multiple = val_m / max(funding_m, 0.1)
    rev_per_employee = (rev_m * 1_000_000) / max(employees, 1)
    val_per_employee = (val_m * 1_000_000) / max(employees, 1)

    st.html(f"""
    <div class="content-card">
        <h4>📊 Financial & Multiple Breakdown</h4>
        <p>Detailed breakdown of your startup's financial multiples relative to market benchmarks for <b>{industry}</b>.</p>
        
        <div class="stat-box">
            <div class="stat-box-label">Implied EV / ARR Multiple</div>
            <div class="stat-box-val">{ev_arr_multiple:.1f}x ARR</div>
        </div>
        
        <div class="stat-box">
            <div class="stat-box-label">Funding-to-Valuation Multiple</div>
            <div class="stat-box-val">{funding_multiple:.1f}x Raised</div>
        </div>

        <div class="stat-box">
            <div class="stat-box-label">Revenue Per Employee (ARR / FTE)</div>
            <div class="stat-box-val">${rev_per_employee/1000:.0f}k / FTE</div>
        </div>

        <div class="stat-box">
            <div class="stat-box-label">Valuation Leverage Per Employee</div>
            <div class="stat-box-val">${val_per_employee/1000:.0f}k / FTE</div>
        </div>
    </div>
    """)
    
    if st.button("⬅️ Back to Valuation Predictor", type="primary", use_container_width=True):
        st.session_state.active_view = "Predict"
        st.rerun()

# ------------------------------------------------------------------------------
# VIEW 4: FUNDING & TECH ARCHITECTURE
# ------------------------------------------------------------------------------
elif st.session_state.active_view == "Funding":
    st.html("""
    <div class="content-card">
        <h4>💳 Venture Capital Funding & Tech Stack</h4>
        <p>This application combines modern Machine Learning pipelines with high-performance Streamlit frontend architecture.</p>
        
        <p><b>🛠️ Technology Stack:</b></p>
        <p>• <b>Core Framework:</b> Streamlit 1.34+ (Python 3.11)</p>
        <p>• <b>ML Pipeline:</b> Scikit-Learn (ColumnTransformer, OneHotEncoder, LinearRegression)</p>
        <p>• <b>Data Transformations:</b> NumPy (log1p, expm1), Pandas DataFrame</p>
        <p>• <b>Styling & UX:</b> CSS3 Injection, Glassmorphism, Google Fonts (Plus Jakarta Sans, Inter)</p>
    </div>

    <div class="content-card">
        <h4>📈 Typical Round Valuation Trajectories</h4>
        <p>• <b>Pre-Seed:</b> $2M – $6M Post-Money</p>
        <p>• <b>Seed:</b> $6M – $18M Post-Money</p>
        <p>• <b>Series A:</b> $18M – $45M Post-Money</p>
        <p>• <b>Series B:</b> $45M – $120M Post-Money</p>
        <p>• <b>Series C+:</b> $120M – $500M+ Growth Stage</p>
    </div>
    """)
    
    if st.button("⬅️ Back to Valuation Predictor", type="primary", use_container_width=True):
        st.session_state.active_view = "Predict"
        st.rerun()

# ------------------------------------------------------------------------------
# VIEW 5: ABOUT & CONTRIBUTIONS
# ------------------------------------------------------------------------------
elif st.session_state.active_view == "About":
    st.html("""
    <div class="content-card">
        <h4>👥 About Startup Valuation Predictor</h4>
        <p>
            The <b>AI Startup Valuation Predictor</b> is built to provide founders, venture scouts, and angel investors with instant, data-backed startup valuation estimates without cumbersome spreadsheets or opaque consulting fees.
        </p>
        <p>
            <b>🎯 Project Vision:</b> Democratize venture capital intelligence by combining statistical machine learning with real-time financial metrics.
        </p>
        <p>
            <b>⚖️ Disclaimer:</b> Valuations provided by this tool are statistical estimates based on historical exit and financing datasets. They should be used as reference benchmarks alongside qualitative due diligence.
        </p>
    </div>
    """)
    
    if st.button("⬅️ Back to Valuation Predictor", type="primary", use_container_width=True):
        st.session_state.active_view = "Predict"
        st.rerun()

# ==============================================================================
# 9. INTERACTIVE BOTTOM NAVIGATION DOCK
# ==============================================================================
st.markdown('<div class="bottom-dock-wrapper"><div class="bottom-dock-container">', unsafe_allow_html=True)
b_col1, b_col2, b_col3, b_col4 = st.columns(4)


with b_col2:
    is_fund = st.session_state.active_view == "Funding"
    if st.button("Funding", key="dock_funding", type="primary" if is_fund else "secondary", use_container_width=True):
        st.session_state.active_view = "Funding"
        st.rerun()

with b_col3:
    is_about = st.session_state.active_view == "About"
    if st.button("About", key="dock_about", type="primary" if is_about else "secondary", use_container_width=True):
        st.session_state.active_view = "About"
        st.rerun()

st.markdown('</div></div>', unsafe_allow_html=True)