# 🦟 Dengue Outbreak Prediction in Sri Lanka
### CM4371 - Machine Learning & Pattern Recognition | Student ID: 214054L

A machine learning web application that predicts dengue outbreak risk at district level in Sri Lanka using XGBoost and SHAP explainability.

## Dataset
- **Source:** Kaggle (Epidemiology Unit, Ministry of Health Sri Lanka)
- **Coverage:** Monthly dengue cases across 26 districts (2010–2021)

##  Model
- **Algorithm:** XGBoost
- **Accuracy:** 88.36%
- **F1 Score:** 0.7311
- **AUC-ROC:** 0.9231

## How to Run

### 1. Clone the repository
git clone https://github.com/DilsaraAbeywarna/214054L_dengue-outbreak-prediction.git
cd 214054L_dengue-outbreak-prediction

### 2. Install dependencies
pip install -r requirements.txt

### 3. Run the app
streamlit run streamlit_app.py

### 4. Open in browser
http://localhost:8501
