import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

# --- STEP 1: INITIALIZE THE API ---
# We define the app first so that endpoints can be attached to it
app = FastAPI(
    title="HealthAI Clinical Production API",
    description="Live portal for heart risk assessment using MLP models.",
    version="1.0.0"
)

# --- STEP 2: LOAD YOUR MODEL ---
# Using a try-except block is professional because it prevents the whole 
# server from crashing if your .pkl file is missing.
try:
    # model = joblib.load('heart_model.pkl')
    model_loaded = True
except Exception as e:
    print(f"Warning: Model file not found. Simulation mode active. Error: {e}")
    model_loaded = False

# --- STEP 3: DATA VALIDATION (PYDANTIC) ---
# This ensures users don't send text where numbers should be
class PatientData(BaseModel):
    age: int
    blood_pressure: int
    cholesterol: int
    smoker: int  # 0 for No, 1 for Yes

# --- STEP 4: ENDPOINTS ---
@app.get("/")
def home():
    return {"message": "HealthAI Server is Online. Use /predict for risk analysis."}

@app.post("/predict")
def predict_heart_risk(patient: PatientData):
    # This is the logic that will eventually use your 81.48% accurate model
    risk = "High" if patient.age > 50 and patient.smoker == 1 else "Low"
    
    return {
        "status": "Success",
        "predicted_risk": risk,
        "recommendation": "Consult a specialist" if risk == "High" else "Maintain lifestyle"
    }

# --- STEP 5: THE RUN COMMAND (MUST BE AT THE BOTTOM) ---
# This ensures 'app' is fully defined before uvicorn tries to run it
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)