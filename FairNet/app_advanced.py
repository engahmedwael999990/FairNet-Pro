import streamlit as st
import pandas as pd
import pickle
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# Import the validated functions from your custom src file
# Note: Ensure your file is named 'mlops_utils.py' or update the name here
from src.mlops_utils import save_feedback, get_learning_factor

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="FairNet Pro | Secure AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS STYLING ---
st.markdown("""
    <style>
    .main { background-color: #f9f9f9; }
    .stButton>button {
        width: 100%;
        background-color: #0068c9;
        color: white;
        border-radius: 5px;
        font-weight: bold;
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    </style>
    """, unsafe_allow_html=True)

# --- SECURITY: LOGIN LOGIC ---
def check_password():
    """Returns True if the user had the correct password."""
    if "password_correct" not in st.session_state:
        st.subheader("🔐 Admin Access Required")
        pwd = st.text_input("Enter Admin Password", type="password")
        if st.button("Unlock Dashboard"):
            if pwd == "depi2026":
                st.session_state["password_correct"] = True
                st.rerun()
            else:
                st.error("🚫 Incorrect Password")
        return False
    return True

# --- LOAD MODELS ---
@st.cache_resource
def load_models():
    with open('models/preprocessor.pkl', 'rb') as f: pre = pickle.load(f)
    with open('models/classifier.pkl', 'rb') as f: clf = pickle.load(f)
    return pre, clf

try:
    preprocessor, classifier = load_models()
except FileNotFoundError:
    st.error("⚠️ Models not found! Please run 'src/3_model_pipeline.py' first.")
    st.stop()

# --- SIDEBAR NAVIGATION ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/1089/1089129.png", width=80)
st.sidebar.title("FairNet Pro 🇪🇬")
st.sidebar.markdown("Secure AI-Driven Internet Optimization")
st.sidebar.divider()

mode = st.sidebar.radio("Navigate to:", 
    ["👤 User Portal", "📊 Admin Analytics", "🧠 MLOps Feedback"],
    index=0
)

if st.sidebar.button("Clear Session / Log Out"):
    for key in st.session_state.keys():
        del st.session_state[key]
    st.rerun()

# ==========================================
# 1. USER PORTAL
# ==========================================
if mode == "👤 User Portal":
    st.title("🚀 Find Your Perfect Internet Plan")
    
    with st.container(border=True):
        st.subheader("📝 Your Profile")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            gov = st.selectbox("📍 Governorate", ['Cairo', 'Alex', 'Delta', 'Upper_Egypt'])
            dev = st.selectbox("📱 Primary Device", ['Mobile', 'PC', 'Tablet', 'IoT'])
        
        with col2:
            inc = st.number_input("💰 Monthly Income (EGP)", 2000, 100000, 6000, step=500)
            use = st.number_input("📡 Est. Usage (GB)", 10, 2000, 150, step=10)
            
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            analyze_btn = st.button("✨ Analyze & Recommend")

    if analyze_btn:
        st.divider()
        # Processing
        aff = inc / 150
        inten = use / (inc / 1000)
        input_df = pd.DataFrame([[gov, dev, inc, use, aff, inten]], 
                                columns=['Governorate', 'Device', 'Income_EGP', 'Usage_GB', 'Affordability_Index', 'Usage_Intensity'])
        
        X_input = preprocessor.transform(input_df)
        cluster = classifier.predict(X_input)[0]
        confidence = np.max(classifier.predict_proba(X_input))
        
        # MLOps factor check
        factor = get_learning_factor()
        
        plans = {
            0: ("Student Saver 🎓", 200, "Optimized for students and gaming."),
            1: ("Cairo Elite 💎", 400, "Maximum speed for high-income professionals."),
            2: ("Family Share 🏠", 300, "Balanced for multiple users and streaming."),
            3: ("IoT Connect 🤖", 50, "Low cost for smart devices and sensors.")
        }
        name, base_price, desc = plans.get(cluster, ("Standard", 150, "General use."))
        
        # Logic adjustment
        final_quota = int(140 * factor)
        if cluster == 0: final_quota = int(250 * factor)
        
        st.subheader(f"🎉 AI Recommendation: {name}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Recommended Quota", f"{final_quota} GB", delta=f"{int((factor-1)*100)}% Boost" if factor > 1 else None)
        m2.metric("Base Price", f"{base_price} EGP")
        m3.metric("AI Confidence", f"{confidence*100:.1f}%")
        st.info(f"**Why this plan?** {desc}")

# ==========================================
# 2. ADMIN ANALYTICS (SECURED)
# ==========================================
elif mode == "📊 Admin Analytics":
    if check_password():
        st.title("📊 ISP Executive Dashboard (Secured)")
        
        try:
            df = pd.read_csv('data/processed/trained_users.csv')
            
            # KPI Metrics
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Users", f"{len(df):,}")
            k2.metric("Avg Income", f"{int(df['Income_EGP'].mean())} EGP")
            k3.metric("Avg Usage", f"{int(df['Usage_GB'].mean())} GB")
            
            # Security Focus: Anomalies from DBSCAN
            anomalies = df[df['Is_Anomaly'] == -1]
            k4.metric("Security Alerts", f"{len(anomalies)}", delta="Review Needed", delta_color="inverse")
            
            st.divider()
            
            # Fraud Investigation Table
            with st.expander("🔍 Fraud & Anomaly Investigation"):
                st.write("DBSCAN identified these users as statistically outside normal patterns.")
                st.dataframe(anomalies)

            # Interactive Charts
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("💰 Regional Economics")
                fig1 = px.box(df, x='Governorate', y='Income_EGP', color='Governorate')
                st.plotly_chart(fig1, use_container_width=True)
            with c2:
                st.subheader("🧬 Segment Clusters")
                fig2 = px.scatter(df.sample(min(len(df), 1000)), x='Income_EGP', y='Usage_GB', color='Cluster_Label')
                st.plotly_chart(fig2, use_container_width=True)
                
        except FileNotFoundError:
            st.warning("⚠️ No data file found. Please run training script first.")

# ==========================================
# 3. MLOPS FEEDBACK (WITH VALIDATION)
# ==========================================
elif mode == "🧠 MLOps Feedback":
    st.title("🧠 Continuous Learning Hub")
    st.markdown("Inputs here train the AI for the next deployment cycle.")
    
    with st.form("feedback_form"):
        st.subheader("Submit Verified User Feedback")
        f_inc = st.number_input("User Income", value=6000)
        f_rec = st.number_input("Quota Recommended (GB)", value=140)
        f_real = st.number_input("Actual Usage (GB)", value=160)
        
        if st.form_submit_button("💾 Log to Feature Store"):
            # Calling the validated function from mlops_utils
            success, message = save_feedback(f_inc, f_rec, f_real)
            if success:
                st.success(message)
                st.toast(message, icon="✅")
            else:
                st.error(message)

    st.divider()
    st.subheader("Historical Feedback Logs")
    if os.path.exists('data/logs/feedback.csv'):
        logs = pd.read_csv('data/logs/feedback.csv')
        st.dataframe(logs.tail(10), use_container_width=True)
    else:
        st.info("No logs found. Waiting for first submission.")