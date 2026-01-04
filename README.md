# HealthAI-Suite-Intelligent-Analytics-for-Patient-Care
“HealthAI Suite is an end-to-end healthcare analytics project that predicts heart disease risk using clinical and lifestyle data. It includes data cleaning, preprocessing, machine learning model training, evaluation, and visualization to support early disease risk assessment and data-driven healthcare decisions.”
# 🏥 HealthAI Clinical Suite

## 📌 Project Overview

**HealthAI Clinical Suite** is an end-to-end **AI-powered heart disease risk assessment system** designed for practical healthcare analytics. The project combines **Machine Learning**, **Explainable AI (SHAP)**, **Interactive Visualization (Streamlit)**, and **Production-Ready APIs (FastAPI)** to deliver a comprehensive clinical decision support tool.

 and demonstrates real-world AI deployment practices including containerization with Docker.

---

## 🎯 Objectives

* Predict the **risk of heart disease** using supervised ML models
* Provide **confidence scores** and **clinical recommendations**
* Explain predictions using **SHAP Explainable AI** techniques
* Offer both **web-based UI** and **REST API** access
* Follow ethical AI and deployment best practices

---

## 🧠 System Architecture

```
User Input (Web / API)
        ↓
Machine Learning Model (Scikit-learn)
        ↓
Prediction + Probability
        ↓
Explainable AI (SHAP)
        ↓
Clinical Recommendation Output
```

---

## 🗂️ Project Structure

```
HealthAI/
│
├── Healthaisuite.ipynb        # Model training & evaluation notebook
├── healthapp.py               # Streamlit clinical dashboard
├── main.py                    # FastAPI production API
├── healthai_heart_model.pkl   # Trained ML model
├── healthai_explainer.pkl     # SHAP explainer
├── requirements.txt           # Python dependencies
├── Docker.txt                 # Docker configuration
└── README.md                  # Project documentation
```

---

## ⚙️ Technologies Used

| Category       | Tools                         |
| -------------- | ----------------------------- |
| Programming    | Python 3.10                   |
| ML Models      | Scikit-learn (MLP / Ensemble) |
| Explainability | SHAP                          |
| Frontend       | Streamlit                     |
| Backend API    | FastAPI, Uvicorn              |
| Deployment     | Docker                        |
| Visualization  | Matplotlib                    |

---

## 📊 Machine Learning Details

* **Problem Type:** Binary Classification (Heart Disease: Yes / No)
* **Input Features (9):**

  * Age
  * Sex
  * Chest Pain Type
  * Blood Pressure
  * Cholesterol
  * Max Heart Rate
  * Exercise-Induced Angina
  * ST Depression
  * Number of Major Vessels
* **Model Output:**

  * Risk Level (High / Low)
  * Probability Score

---

## 🔍 Explainable AI (SHAP)

The system integrates **SHAP Waterfall Plots** to:

* Identify which features increased risk
* Identify which features reduced risk
* Improve transparency and clinical trust

Red bars indicate increased risk, blue bars indicate reduced risk.

---

## 🌐 Streamlit Clinical Dashboard

**File:** `healthapp.py`

### Features:

* Interactive patient input panel
* Real-time heart risk prediction
* Confidence-based recommendations
* SHAP Explainable AI visualization
* Ethical AI disclaimer
* Emergency symptom triage chatbot

### Run Locally:

```bash
streamlit run healthapp.py
```

Access at: `http://localhost:8501`

---

## 🚀 FastAPI Production API

**File:** `main.py`

### API Endpoints:

| Method | Endpoint   | Description           |
| ------ | ---------- | --------------------- |
| GET    | `/`        | Server health check   |
| POST   | `/predict` | Heart risk prediction |

### Run API:

```bash
python main.py
```

API runs at: `http://127.0.0.1:8000`

---

## 🐳 Docker Deployment

**File:** `Docker.txt`

### Build Image:

```bash
docker build -t healthai .
```

### Run Container:

```bash
docker run -p 8501:8501 healthai
```

---

## 📦 Installation & Setup

```bash
pip install -r requirements.txt
```

**Recommended Python Version:** 3.10

---

## ⚠️ Ethical AI Statement

This system is a **clinical decision support tool** and **not a medical diagnosis system**. Predictions are based on statistical models and must be validated by qualified healthcare professionals.



## 🏁 Conclusion

HealthAI Clinical Suite showcases how **Artificial Intelligence can responsibly assist healthcare decision-making** by combining accuracy, transparency, and production readiness.

---

**Author:** Tamilselvi Nataraj
**Degree:** MSc Software Engineering
**Project Type:** Real world clinical analytics
