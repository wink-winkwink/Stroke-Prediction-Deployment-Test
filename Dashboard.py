import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Stroke Prediction Confidence", layout="wide")

# --- LOAD MODELS ---
# Make sure your .pkl files are in the same folder as this app.py
@st.cache_resource
def load_models():
    lr = joblib.load('stroke_model_Logistic_Regression.pkl')
    rf = joblib.load('stroke_model_Random_Forest.pkl')
    hgb = joblib.load('stroke_model_Gradient_Boosted.pkl')
    return lr, rf, hgb

try:
    lr_model, rf_model, hgb_model = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# --- SIDEBAR INPUTS ---
st.sidebar.header("Patient Input Data")

gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
age = st.sidebar.slider("Age", 0, 120, 30)
hypertension = st.sidebar.selectbox("Hypertension", ["No", "Yes"])
heart_disease = st.sidebar.selectbox("Heart Disease", ["No", "Yes"])
ever_married = st.sidebar.selectbox("Ever Married", ["No", "Yes"])
work_type = st.sidebar.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
residence_type = st.sidebar.selectbox("Residence Type", ["Urban", "Rural"])
avg_glucose = st.sidebar.slider("Avg. Glucose Level", 50.0, 300.0, 100.0, 0.1)
bmi = st.sidebar.slider("BMI", 10.0, 60.0, 25.0, 0.1)
smoking_status = st.sidebar.selectbox("Smoking Status", ["formerly smoked", "never smoked", "smokes", "Unknown"])

# --- PREPROCESSING FUNCTION ---
def preprocess_input(gender, age, hypertension, heart_disease, ever_married, 
                     work_type, residence_type, avg_glucose, bmi, smoking_status):
    
    # 1. Map inputs to numeric format (matching your training data)
    data = {
        'age': [age],
        'hypertension': [1 if hypertension == "Yes" else 0],
        'heart_disease': [1 if heart_disease == "Yes" else 0],
        'avg_glucose_level': [avg_glucose],
        'bmi': [bmi],
        'gender': [gender],
        'ever_married': [ever_married],
        'work_type': [work_type],
        'Residence_type': [residence_type],
        'smoking_status': [smoking_status]
    }
    
    input_df = pd.DataFrame(data)
    
    # 2. One-Hot Encoding (matching the feature names from your models)
    # We use get_dummies and then reindex to ensure all training columns are present
    categorical_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
    input_encoded = pd.get_dummies(input_df, columns=categorical_cols)
    
    # Use the feature names from one of your models (e.g., Logistic Regression)
    expected_features = lr_model.feature_names_in_
    
    # Add missing columns with 0 and reorder
    for col in expected_features:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
            
    return input_encoded[expected_features]

# Prepare data
X_final = preprocess_input(gender, age, hypertension, heart_disease, ever_married, 
                          work_type, residence_type, avg_glucose, bmi, smoking_status)

# --- PREDICTION ---
prob_lr = lr_model.predict_proba(X_final)[:, 1][0]
prob_rf = rf_model.predict_proba(X_final)[:, 1][0]
prob_hgb = hgb_model.predict_proba(X_final)[:, 1][0]

# --- UI DISPLAY ---
st.title("🧠 Stroke Prediction Confidence Score")
st.markdown("This dashboard calculates the **confidence level (%)** for stroke risk based on your inputs.")


# 1. Dictionary of Thresholds (Each model has its own optimal point)
THRESHOLDS = {
    "Logistic Regression": 0.5099,  
    "Random Forest": 0.6066,        
    "Gradient Boosting": 0.6500    
}

def check_risk(prob, model_name):
    t = THRESHOLDS[model_name]
    is_risk = prob >= t
    return is_risk, t

# 2. Updated function to accept 'threshold_value'
def create_gauge_chart(probability, title, color, threshold_value):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = probability * 100,
        title = {'text': title, 'font': {'size': 20}},
        number = {'suffix': "%", 'font': {'size': 35}},
        gauge = {
            'axis': {'range': [0, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, threshold_value * 100], 'color': "#f0f0f0"}, # Normal range
                {'range': [threshold_value * 100, 100], 'color': "#ffe6e6"} # Risk range
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': threshold_value * 100 # Set red line to match model's threshold
            }
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    return fig

# 3. Display Gauges with specific thresholds
st.write("---")
c1, c2, c3 = st.columns(3)

with c1:
    # Pass LR threshold (50.99%)
    st.plotly_chart(create_gauge_chart(
        prob_lr, "Logistic Regression", "#1f77b4", THRESHOLDS["Logistic Regression"]
    ), use_container_width=True)

with c2:
    # Pass RF threshold (60.66%)
    st.plotly_chart(create_gauge_chart(
        prob_rf, "Random Forest", "#2ca02c", THRESHOLDS["Random Forest"]
    ), use_container_width=True)

with c3:
    # Pass HGB threshold (65.00%)
    st.plotly_chart(create_gauge_chart(
        prob_hgb, "HistGradientBoosting", "#d62728", THRESHOLDS["Gradient Boosting"]
    ), use_container_width=True)

# --- RISK SUMMARY LOGIC ---
# 1. Calculate the average probability from the 3 models
avg_prob = (prob_lr + prob_rf + prob_hgb) / 3

# 2. Calculate the average of the three optimal thresholds
avg_threshold = sum(THRESHOLDS.values()) / len(THRESHOLDS)

st.write("---")
st.subheader("Summary Report")

# 3. Compare average prediction vs average threshold
if avg_prob > avg_threshold:
    st.error(
        f"⚠️ **HIGH RISK ALERT**: The average confidence score is **{avg_prob*100:.2f}%**, "
        f"which exceeds the average model threshold of **{avg_threshold*100:.2f}%**."
    )
    st.markdown("Immediate clinical consultation and further diagnostic tests are highly recommended.")
else:
    st.success(
        f"✅ **LOW RISK**: The average confidence score is **{avg_prob*100:.2f}%**, "
        f"which is below the average safety threshold of **{avg_threshold*100:.2f}%**."
    )
    st.markdown("The current parameters do not indicate a high risk of stroke according to the model consensus.")

# Technical Footnote
st.info(
    f"**Note:** The threshold for each model is optimized to maximize **Recall**. "
    f"The combined threshold used for this summary is **{avg_threshold:.4f}**."
)