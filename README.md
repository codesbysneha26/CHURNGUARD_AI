# CHURNGUARD AI
### Customer Churn Prediction & Retention Intelligence System

CHURNGUARD AI is a machine learning-based application that predicts customer churn risk and provides insights to support customer retention decisions.

## Project Overview
The project uses the IBM Telco Customer Churn dataset to analyze customer behavior and predict whether a customer is likely to leave a telecom service.

## Key Features
- Interactive Streamlit dashboard
- Customer churn analytics and visualizations
- Individual customer churn prediction
- Low, Medium, and High risk categorization
- Retention recommendations
- Model performance comparison

## Machine Learning Models
Two models were trained and evaluated:
- Logistic Regression
- Random Forest Classifier

**Selected Model:** Logistic Regression

It achieved a ROC-AUC score of 0.8420 on the test dataset.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib

## Project Structure
- `app.py` – Streamlit dashboard
- `eda_and_clean.py` – Data cleaning and exploratory analysis
- `train_models.py` – Model training and evaluation
- `requirements.txt` – Python dependencies
- `models/` – Trained model and evaluation metrics
- `assets/` – Visualization charts
- `screenshots/` – Dashboard screenshots

## Dataset
IBM Telco Customer Churn Dataset:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Model Performance
Logistic Regression:
- Accuracy: 80.55%
- Precision: 65.72%
- Recall: 55.88%
- F1 Score: 60.40%
- ROC-AUC: 84.20%

## How to Run

1. Clone or download this repository.
2. Install the dependencies:

   `pip install -r requirements.txt`

3. Run the application:

   `streamlit run app.py`

## Limitations
The model does not identify every customer who may churn. Predictions are estimates and should support, not replace, business decisions.

## Project Purpose
Developed as an academic AI/ML project demonstrating data preprocessing, exploratory analysis, machine learning, model evaluation, and interactive dashboard development.
