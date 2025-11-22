import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Personality Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- 2. Professional Custom CSS ---
st.markdown("""
    <style>
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    
    [data-testid="stMainBlockContainer"] {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        min-height: 100vh;
        padding: 0;
    }
    
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    }
    
    .main {
        background: transparent;
    }
    
    /* Container Styling */
    .content-wrapper {
        max-width: 1200px;
        margin: 0 auto;
        padding: 40px 20px;
    }
    
    /* Header Styling */
    .header-section {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        border-radius: 20px;
        padding: 50px 40px;
        margin-bottom: 40px;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
    }
    
    .header-title {
        color: #0ea5e9;
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 10px;
        text-shadow: 0 2px 10px rgba(14, 165, 233, 0.3);
    }
    
    .header-subtitle {
        color: #cbd5e1;
        font-size: 16px;
        font-weight: 300;
        letter-spacing: 0.5px;
    }
    
    /* Form Container */
    .form-section {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-radius: 20px;
        padding: 40px;
        margin-bottom: 30px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 15px 40px rgba(0, 0, 0, 0.2);
    }
    
    .form-title {
        color: #e2e8f0;
        font-size: 24px;
        font-weight: 700;
        margin-bottom: 30px;
        padding-bottom: 15px;
        border-bottom: 2px solid #0ea5e9;
    }
    
    /* Input Fields */
    .stSlider > div > div > div > div > div {
        background: #334155;
    }
    
    .stNumberInput > div > div > input,
    .stSelectbox > div > div > select {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(14, 165, 233, 0.3) !important;
        border-radius: 8px !important;
        padding: 10px 12px !important;
        font-size: 14px !important;
    }
    
    .stSelectbox > div > div > select:hover,
    .stNumberInput > div > div > input:hover {
        border-color: #0ea5e9 !important;
    }
    
    .stSelectbox > div > div > select:focus,
    .stNumberInput > div > div > input:focus {
        border-color: #0ea5e9 !important;
        box-shadow: 0 0 0 3px rgba(14, 165, 233, 0.1) !important;
    }
    
    /* Label Styling */
    .stSlider > label,
    .stNumberInput > label,
    .stSelectbox > label {
        color: #cbd5e1 !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        letter-spacing: 0.3px !important;
    }
    
    /* Button Styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #0ea5e9 0%, #06b6d4 100%);
        color: #ffffff;
        border-radius: 10px;
        padding: 14px 24px;
        font-weight: 700;
        border: none;
        font-size: 16px;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 10px 30px rgba(14, 165, 233, 0.3);
        letter-spacing: 0.5px;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #06b6d4 0%, #14b8a6 100%);
        box-shadow: 0 15px 40px rgba(14, 165, 233, 0.5);
        transform: translateY(-2px);
    }
    
    .stButton > button:active {
        transform: translateY(0);
    }
    
    /* Result Boxes */
    .result-section {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-radius: 20px;
        padding: 40px;
        margin-top: 30px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 15px 40px rgba(0, 0, 0, 0.2);
        animation: slideUp 0.5s ease;
    }
    
    @keyframes slideUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    .result-box {
        padding: 35px;
        border-radius: 15px;
        text-align: center;
        margin: 20px 0;
        border: 2px solid;
        box-shadow: 0 15px 40px rgba(0, 0, 0, 0.2);
    }
    
    .introvert-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-color: #06b6d4;
        box-shadow: 0 15px 40px rgba(6, 182, 212, 0.2);
    }
    
    .extrovert-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-color: #f59e0b;
        box-shadow: 0 15px 40px rgba(245, 158, 11, 0.2);
    }
    
    .result-icon {
        font-size: 56px;
        margin-bottom: 20px;
    }
    
    .result-title {
        font-size: 32px;
        font-weight: 800;
        margin-bottom: 10px;
        letter-spacing: 1px;
    }
    
    .introvert-box .result-title {
        color: #06b6d4;
    }
    
    .extrovert-box .result-title {
        color: #f59e0b;
    }
    
    .confidence-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        padding: 8px 16px;
        margin: 15px 0;
        font-size: 14px;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .introvert-box .confidence-badge {
        border-color: #06b6d4;
    }
    
    .extrovert-box .confidence-badge {
        border-color: #f59e0b;
    }
    
    .result-description {
        color: #cbd5e1;
        font-size: 16px;
        line-height: 1.8;
        margin-top: 20px;
        font-weight: 300;
    }
    
    /* Insight Section */
    .insight-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
        gap: 15px;
        margin-top: 25px;
    }
    
    .insight-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        color: #cbd5e1;
        font-size: 13px;
        backdrop-filter: blur(10px);
    }
    
    .insight-value {
        font-size: 24px;
        font-weight: 700;
        color: #0ea5e9;
        margin-bottom: 5px;
    }
    
    /* Error Message */
    .error-message {
        background: rgba(239, 68, 68, 0.1);
        border: 2px solid #ef4444;
        border-radius: 12px;
        padding: 20px;
        color: #fca5a5;
        text-align: center;
        font-weight: 500;
    }
    
    /* Columns Layout */
    .input-column {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 25px;
        backdrop-filter: blur(10px);
    }
    
    hr {
        border-color: rgba(255, 255, 255, 0.1);
        margin: 30px 0;
    }
    </style>
""", unsafe_allow_html=True)

# --- 3. Load Model & Artifacts ---
@st.cache_resource
def load_artifacts():
    try:
        return joblib.load('personality_model_system.pkl')
    except FileNotFoundError:
        return None

artifacts = load_artifacts()

# --- 4. Header Section ---
st.markdown("""
    <div class='header-section'>
        <div class='header-title'>🧠 Personality Predictor</div>
        <div class='header-subtitle'>Discover Your Personality Type Based on Behavioral Patterns</div>
    </div>
""", unsafe_allow_html=True)

if artifacts is None:
    st.markdown("""
        <div class='error-message'>
            ⚠️ Model file not found! Please run 'train_and_save.py' first to generate the model.
        </div>
    """, unsafe_allow_html=True)
    st.stop()

model = artifacts['model']
scaler = artifacts['scaler']
bin_edges = artifacts['bin_edges']
poly = artifacts['poly_transformer']
feature_names = artifacts['feature_names']
classes = artifacts['target_classes']

# --- 5. Input Form ---
# st.markdown("<div class='form-section'>", unsafe_allow_html=True)
st.markdown("<div class='form-title'>📋 Your Behavioral Profile</div>", unsafe_allow_html=True)

with st.form("prediction_form"):
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        # st.markdown("<div class='input-column'>", unsafe_allow_html=True)
        st.markdown("**🏠 Personal Habits**", unsafe_allow_html=True)
        time_alone = st.slider("Hours spent alone per day", 0, 24, 4, help="How many hours do you typically spend alone?")
        going_outside = st.slider("Frequency of going outside (1-10)", 1, 10, 5, help="1 = rarely, 10 = very frequently")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # st.markdown("<div class='input-column'>", unsafe_allow_html=True)
        st.markdown("**😰 Social Anxiety**", unsafe_allow_html=True)
        stage_fear = st.selectbox("Do you experience stage fright?", ["No", "Yes"], help="Do you feel anxious speaking in front of groups?")
        drained = st.selectbox("Do you feel drained after socializing?", ["No", "Yes"], help="Does social interaction exhaust your energy?")
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("<div class='input-column'>", unsafe_allow_html=True)
        st.markdown("**👥 Social Life**", unsafe_allow_html=True)
        social_attendance = st.number_input("Social events attended per month", 0, 30, 5, help="Average number of social gatherings")
        friends_size = st.number_input("Size of your friend circle", 0, 1000, 10, help="Approximate number of close friends")
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='input-column'>", unsafe_allow_html=True)
        st.markdown("**📱 Digital Presence**", unsafe_allow_html=True)
        post_frequency = st.slider("Social media posts per week", 0, 50, 5, help="How frequently do you post on social media?")
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    submit_btn = st.form_submit_button("🔍 Analyze My Personality", use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

# --- 6. Prediction Logic ---
if submit_btn:
    input_data = {
        'Time_spent_Alone': time_alone,
        'Social_event_attendance': social_attendance,
        'Going_outside': going_outside,
        'Friends_circle_size': friends_size,
        'Post_frequency': post_frequency,
        'Stage_fear_Yes': 1 if stage_fear == 'Yes' else 0,
        'Drained_after_socializing_Yes': 1 if drained == 'Yes' else 0
    }
    df = pd.DataFrame([input_data])

    # Feature Engineering
    df['Alone_to_Social_Ratio'] = df['Time_spent_Alone'] / (df['Social_event_attendance'] + 1)
    df['Social_Comfort_Index'] = (df['Friends_circle_size'] + df['Post_frequency'] - df['Stage_fear_Yes']) / 3
    df['Social_Overload'] = df['Drained_after_socializing_Yes'] * df['Social_event_attendance']
    
    # Binning
    val = df['Time_spent_Alone'].iloc[0]
    is_medium = 0
    is_high = 0
    
    if val > bin_edges[2]:
        is_high = 1
    elif val > bin_edges[1]:
        is_medium = 1
    
    df['Time_spent_Alone_Binned_High'] = is_high
    df['Time_spent_Alone_Binned_Medium'] = is_medium
    
    # Polynomial Features
    poly_cols = ['Time_spent_Alone', 'Social_event_attendance', 'Friends_circle_size']
    poly_feats = poly.transform(df[poly_cols])
    poly_names = poly.get_feature_names_out(poly_cols)
    
    poly_df = pd.DataFrame(poly_feats, columns=poly_names)
    df[poly_names] = poly_df

    df_final = df[feature_names]
    input_scaled = scaler.transform(df_final)

    prediction_idx = model.predict(input_scaled)[0]
    prediction_prob = model.predict_proba(input_scaled)[0]
    
    predicted_class = classes[prediction_idx]
    confidence = prediction_prob[prediction_idx] * 100
    other_confidence = (1 - prediction_prob[prediction_idx]) * 100

    # Display Results
    st.markdown("<div class='result-section'>", unsafe_allow_html=True)
    
    if predicted_class == "Extrovert":
        st.markdown(f"""
            <div class='result-box extrovert-box'>
                <div class='result-icon'>🎉</div>
                <div class='result-title'>Extrovert</div>
                <div class='confidence-badge'>Confidence: <strong>{confidence:.1f}%</strong></div>
                <div class='result-description'>
                    You are an energetic and social person who thrives in group settings. You recharge through social interactions and enjoy being the center of attention. Your open and enthusiastic nature makes you a natural connector.
                </div>
                <div class='insight-grid'>
                    <div class='insight-card'>
                        <div class='insight-value'>{int(social_attendance)}</div>
                        <div>Social Events</div>
                    </div>
                    <div class='insight-card'>
                        <div class='insight-value'>{int(friends_size)}</div>
                        <div>Friend Circle</div>
                    </div>
                    <div class='insight-card'>
                        <div class='insight-value'>{int(post_frequency)}</div>
                        <div>Posts/Week</div>
                    </div>
                    <div class='insight-card'>
                        <div class='insight-value'>{other_confidence:.0f}%</div>
                        <div>Introvert Match</div>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div class='result-box introvert-box'>
                <div class='result-icon'>🤝</div>
                <div class='result-title'>Introvert</div>
                <div class='confidence-badge'>Confidence: <strong>{confidence:.1f}%</strong></div>
                <div class='result-description'>
                    You are a thoughtful and reflective person who finds energy in solitude. You prefer meaningful one-on-one conversations over large groups and take time to recharge away from social stimulation. Your depth and focus are your strengths.
                </div>
                <div class='insight-grid'>
                    <div class='insight-card'>
                        <div class='insight-value'>{int(time_alone)}</div>
                        <div>Hours Alone/Day</div>
                    </div>
                    <div class='insight-card'>
                        <div class='insight-value'>{int(friends_size)}</div>
                        <div>Close Friends</div>
                    </div>
                    <div class='insight-card'>
                        <div class='insight-value'>{int(social_attendance)}</div>
                        <div>Events/Month</div>
                    </div>
                    <div class='insight-card'>
                        <div class='insight-value'>{other_confidence:.0f}%</div>
                        <div>Extrovert Match</div>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)