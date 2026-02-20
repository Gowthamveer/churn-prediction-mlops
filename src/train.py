import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import mlflow
import mlflow.sklearn
import joblib
import time
import os

def train(data_path='data/processed', model_path='models'):
    # Load data
    X_train = np.load(f'{data_path}/X_train.npy')
    X_test  = np.load(f'{data_path}/X_test.npy')
    y_train = np.load(f'{data_path}/y_train.npy')
    y_test  = np.load(f'{data_path}/y_test.npy')

    # Setup MLflow
    os.makedirs('mlflow_logs', exist_ok=True)
    mlflow_path = os.path.abspath('mlflow_logs')
    mlflow.set_tracking_uri(f'sqlite:///{mlflow_path}/mlflow.db')
    mlflow.set_experiment('churn-prediction')

    models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'XGBoost':      XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, verbosity=0),
        'LightGBM':     LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, verbose=-1)
    }

    results = {}

    for name, model in models.items():
        print(f"⏳ Training {name}...")
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        metrics = {
            'accuracy': accuracy_score(y_test, preds),
            'f1':       f1_score(y_test, preds),
            'roc_auc':  roc_auc_score(y_test, probs),
            'time':     elapsed
        }

        results[name] = {'model': model, **metrics}

        # Log to MLflow
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model_type", name)
            mlflow.log_metric("accuracy",  metrics['accuracy'])
            mlflow.log_metric("f1_score",  metrics['f1'])
            mlflow.log_metric("roc_auc",   metrics['roc_auc'])
            mlflow.sklearn.log_model(model, name)

        # Save model
        os.makedirs(model_path, exist_ok=True)
        joblib.dump(model, f'{model_path}/{name}.pkl')
        print(f"✅ {name} — ROC-AUC: {metrics['roc_auc']:.4f} | F1: {metrics['f1']:.4f}")

    # Select best model
    best_name = max(results, key=lambda x: results[x]['roc_auc'])
    print(f"\n🏆 Best Model: {best_name} — ROC-AUC: {results[best_name]['roc_auc']:.4f}")

    return results, best_name

if __name__ == "__main__":
    train()