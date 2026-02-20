import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os

def preprocess(data_path, model_path):
    # Load data
    df = pd.read_csv(data_path)

    # Fix TotalCharges
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    # Drop customerID
    df.drop('customerID', axis=1, inplace=True)

    # Convert target
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Feature engineering
    df['AvgMonthlyCharges']   = df['TotalCharges'] / (df['tenure'] + 1)
    df['ChargesPerService']   = df['MonthlyCharges'] / (df['tenure'] + 1)
    df['IsSeniorWithPartner'] = ((df['SeniorCitizen'] == 1) & (df['Partner'] == 'Yes')).astype(int)
    df['HasMultipleServices'] = ((df['PhoneService'] == 'Yes') & (df['InternetService'] != 'No')).astype(int)
    df['IsLongTermCustomer']  = (df['tenure'] > 24).astype(int)
    df['IsHighValueCustomer'] = (df['MonthlyCharges'] > df['MonthlyCharges'].median()).astype(int)

    # Encode binary columns
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService',
                   'PaperlessBilling', 'MultipleLines', 'OnlineSecurity',
                   'OnlineBackup', 'DeviceProtection', 'TechSupport',
                   'StreamingTV', 'StreamingMovies']
    for col in binary_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # One hot encode
    df = pd.get_dummies(df, columns=['InternetService', 'Contract', 'PaymentMethod'])

    # Split
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_balanced)
    X_test_scaled  = scaler.transform(X_test)

    # Save
    os.makedirs(model_path, exist_ok=True)
    joblib.dump(scaler, f'{model_path}/scaler.pkl')
    pd.Series(list(X.columns)).to_csv('data/processed/feature_names.csv', index=False)
    np.save('data/processed/X_train.npy', X_train_scaled)
    np.save('data/processed/X_test.npy',  X_test_scaled)
    np.save('data/processed/y_train.npy', y_train_balanced)
    np.save('data/processed/y_test.npy',  y_test)

    print("✅ Preprocessing complete!")
    return X_train_scaled, X_test_scaled, y_train_balanced, y_test
if __name__ == "__main__":
    import os
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    preprocess(
        data_path='data/raw/telco_churn.csv',
        model_path='models'
    )