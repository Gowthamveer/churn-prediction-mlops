from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np
import pandas as pd

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts customer churn using XGBoost",
    version="1.0"
)

model   = joblib.load("models/XGBoost.pkl")
scaler  = joblib.load("models/scaler.pkl")
features = pd.read_csv("data/processed/feature_names.csv")["0"].tolist()

class CustomerData(BaseModel):
    tenure: float
    MonthlyCharges: float
    TotalCharges: float
    SeniorCitizen: int
    Partner: int
    Dependents: int
    PhoneService: int
    MultipleLines: int
    OnlineSecurity: int
    OnlineBackup: int
    DeviceProtection: int
    TechSupport: int
    StreamingTV: int
    StreamingMovies: int
    PaperlessBilling: int
    gender: int
    InternetService_DSL: int
    InternetService_Fiber_optic: int
    InternetService_No: int
    Contract_Month_to_month: int
    Contract_One_year: int
    Contract_Two_year: int
    PaymentMethod_Bank_transfer: int
    PaymentMethod_Credit_card: int
    PaymentMethod_Electronic_check: int
    PaymentMethod_Mailed_check: int
    AvgMonthlyCharges: float
    ChargesPerService: float
    IsSeniorWithPartner: int
    HasMultipleServices: int
    IsLongTermCustomer: int
    IsHighValueCustomer: int

class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    risk_level: str
    message: str

@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running!"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):
    try:
        data = np.array([[
            customer.tenure, customer.MonthlyCharges, customer.TotalCharges,
            customer.SeniorCitizen, customer.Partner, customer.Dependents,
            customer.PhoneService, customer.MultipleLines, customer.OnlineSecurity,
            customer.OnlineBackup, customer.DeviceProtection, customer.TechSupport,
            customer.StreamingTV, customer.StreamingMovies, customer.PaperlessBilling,
            customer.gender, customer.InternetService_DSL,
            customer.InternetService_Fiber_optic, customer.InternetService_No,
            customer.Contract_Month_to_month, customer.Contract_One_year,
            customer.Contract_Two_year, customer.PaymentMethod_Bank_transfer,
            customer.PaymentMethod_Credit_card, customer.PaymentMethod_Electronic_check,
            customer.PaymentMethod_Mailed_check, customer.AvgMonthlyCharges,
            customer.ChargesPerService, customer.IsSeniorWithPartner,
            customer.HasMultipleServices, customer.IsLongTermCustomer,
            customer.IsHighValueCustomer
        ]])

        scaled     = scaler.transform(data)
        prediction = model.predict(scaled)[0]
        probability = model.predict_proba(scaled)[0][1]

        if probability >= 0.7:
            risk_level = "High Risk"
            message    = "Customer is very likely to churn. Immediate action recommended."
        elif probability >= 0.4:
            risk_level = "Medium Risk"
            message    = "Customer has moderate churn risk. Consider retention offers."
        else:
            risk_level = "Low Risk"
            message    = "Customer is unlikely to churn."

        return PredictionResponse(
            churn_prediction=int(prediction),
            churn_probability=round(float(probability) * 100, 2),
            risk_level=risk_level,
            message=message
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))