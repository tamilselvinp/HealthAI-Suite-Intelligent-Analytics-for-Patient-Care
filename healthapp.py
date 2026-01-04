import streamlit as st
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import numpy as np

# 1. Page Configuration
st.set_page_config(page_title="HealthAI Clinical Suite", layout="wide")

st.title("🏥 HealthAI: Intelligent Heart Analytics")
st.markdown("---")

# 2. Load the Real "Brain" (Model & Explainer)
@st.cache_resource
def load_clinical_assets():
    # Ensure these files are in the same folder as this script
    model = joblib.load('healthai_heart_model.pkl')
    explainer = joblib.load('healthai_explainer.pkl')
    from transformers import pipeline
    triage_pipe = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    return model, explainer, triage_pipe

try:
    model, explainer, triage_pipe = load_clinical_assets()
    st.sidebar.success("✅ Clinical Model Loaded")
except Exception as e:
    st.sidebar.error("❌ Model Files Not Found. Run the Notebook export cell first.")

# 3. Input Portal (Optimized for your 9 Key Features)
st.sidebar.header("Patient Input Portal")

def get_clinical_inputs():
    # These sliders/inputs match the 9 features your model expects
    age = st.sidebar.slider("Age", 20, 80, 50)
    sex = st.sidebar.selectbox("Sex (1=Male, 0=Female)", [1, 0])
    cp = st.sidebar.selectbox("Chest Pain Type (1-4)", [1, 2, 3, 4])
    bp = st.sidebar.number_input("Resting Blood Pressure", 80, 200, 120)
    chol = st.sidebar.number_input("Serum Cholesterol", 100, 500, 200)
    max_hr = st.sidebar.slider("Max Heart Rate Achieved", 60, 220, 150)
    angina = st.sidebar.selectbox("Exercise Induced Angina (1=Yes, 0=No)", [0, 1])
    st_dep = st.sidebar.number_input("ST Depression", 0.0, 6.0, 1.0)
    vessels = st.sidebar.selectbox("Major Vessels Colored by Fluro (0-3)", [0, 1, 2, 3])

    data = {
        'Age': age, 'Sex': sex, 'Chest pain type': cp, 'BP': bp,
        'Cholesterol': chol, 'Max HR': max_hr, 'Exercise angina': angina,
        'ST depression': st_dep, 'Number of vessels fluro': vessels
    }
    return pd.DataFrame(data, index=[0])

input_df = get_clinical_inputs()

# 4. Prediction & Explainability Logic
col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("Diagnostic Assessment")
    if st.button("Generate Cardiac Report"):
        # Run Prediction
        prediction = model.predict(input_df)
        probability = model.predict_proba(input_df)[0][1]
        
        # Display Result
        if prediction[0] == 1:
            st.error(f"### RISK LEVEL: HIGH")
            st.write(f"Confidence: {probability*100:.1f}%")
            st.warning("⚠️ Clinical Action Required: Schedule immediate cardiac stress test.")
        else:
            st.success(f"### RISK LEVEL: LOW")
            st.write(f"Confidence: {(1-probability)*100:.1f}%")
            st.info("✅ Recommendation: Routine annual follow-up.")

with col2:
    st.subheader("Explainable AI (SHAP) Insights")
    if 'prediction' in locals():
        # Generate the Waterfall Plot for the dashboard
        # We use [1] for the positive heart disease class
        shap_vals = explainer.shap_values(input_df)
        
        # Determine the base value (average risk)
        base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value
        
        # Create the Explanation object
        # Note: Select [1] for multi-class SHAP outputs
        exp = shap.Explanation(
            values=shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0],
            base_values=float(base_val[1] if isinstance(base_val, (list, np.ndarray)) else base_val),
            data=input_df.iloc[0],
            feature_names=input_df.columns.tolist()
        )
        
        # Render the plot
        fig, ax = plt.subplots()
        shap.plots.waterfall(exp, show=False)
        st.pyplot(plt.gcf())
        st.caption("Red bars = Factors increasing risk | Blue bars = Factors decreasing risk")

# 5. Ethical AI Statement
st.divider()
st.info("**Ethical AI Note:** This suite is a clinical decision support tool. Interpretations are based on statistical probability and should be validated by a licensed medical professional.")
# --- HealthAI Emergency Triage Chatbot ---

st.divider()
st.header("💬 HealthAI Emergency Triage Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Describe your symptoms (e.g., 'I have a sharp pain in my chest')"):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Triage Response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing symptoms..."):
            # Using the logic from Step 2
            triage_result = triage_pipe(prompt)[0]
            if triage_result['label'] in ['fear', 'surprise'] or "chest" in prompt.lower():
                response = "🚨 **TRIAGE ALERT: HIGH URGENCY.** Based on your description, this could be serious. Please seek immediate medical attention."
            else:
                response = "ℹ️ **TRIAGE NOTE: LOW URGENCY.** Your symptoms do not appear to be an emergency. However, please consult a doctor for a full evaluation."
            
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})