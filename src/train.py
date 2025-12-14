"""
Model Training Script

This script:
1. Loads processed data
2. Trains multiple models (Logistic Regression, Random Forest, XGBoost, LightGBM)
3. Performs hyperparameter tuning
4. Tracks experiments with MLflow
5. Registers best model in MLflow Model Registry
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, classification_report, 
                            confusion_matrix, roc_curve)
import xgboost as xgb
import lightgbm as lgb
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
from mlflow.models import infer_signature
import logging
import os
from datetime import datetime
import sys

from src.data_processing import process_data, get_feature_columns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_processed_data(file_path: str) -> pd.DataFrame:
    """Load processed data."""
    logger.info(f"Loading processed data from {file_path}")
    df = pd.read_csv(file_path)
    logger.info(f"Loaded {len(df)} records")
    return df


def prepare_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Prepare data for training by splitting features and target.
    
    Returns:
        X_train, X_test, y_train, y_test, feature_names
    """
    logger.info("Preparing data for training")
    
    # Get feature columns
    feature_cols = get_feature_columns(df)
    
    # Separate features and target
    X = df[feature_cols].copy()
    y = df['is_high_risk'].copy()
    
    # Handle categorical columns (label encode)
    categorical_cols = X.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
    
    # Fill any remaining NaN values
    X = X.fillna(0)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Training set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples")
    logger.info(f"Feature count: {len(feature_cols)}")
    
    return X_train, X_test, y_train, y_test, feature_cols


def evaluate_model(y_true, y_pred, y_pred_proba=None):
    """Calculate evaluation metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
    
    return metrics


def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Train Logistic Regression model."""
    logger.info("Training Logistic Regression")
    
    with mlflow.start_run(run_name="Logistic_Regression"):
        # Hyperparameter tuning
        param_grid = {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
        
        lr = LogisticRegression(random_state=42, max_iter=1000)
        grid_search = GridSearchCV(lr, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        
        # Predictions
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        metrics = evaluate_model(y_test, y_pred, y_pred_proba)
        
        # Log to MLflow
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(best_model, "model")
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Metrics: {metrics}")
        
        return best_model, metrics


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest model."""
    logger.info("Training Random Forest")
    
    with mlflow.start_run(run_name="Random_Forest"):
        # Hyperparameter tuning
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        grid_search = RandomizedSearchCV(rf, param_grid, cv=5, scoring='roc_auc', 
                                        n_iter=20, random_state=42, n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        
        # Predictions
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        metrics = evaluate_model(y_test, y_pred, y_pred_proba)
        
        # Log to MLflow
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(best_model, "model")
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Metrics: {metrics}")
        
        return best_model, metrics


def train_xgboost(X_train, X_test, y_train, y_test):
    """Train XGBoost model."""
    logger.info("Training XGBoost")
    
    with mlflow.start_run(run_name="XGBoost"):
        # Hyperparameter tuning
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0]
        }
        
        xgb_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss')
        grid_search = RandomizedSearchCV(xgb_model, param_grid, cv=5, scoring='roc_auc',
                                         n_iter=20, random_state=42, n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        
        # Predictions
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        metrics = evaluate_model(y_test, y_pred, y_pred_proba)
        
        # Log to MLflow
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(best_model, "model")
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Metrics: {metrics}")
        
        return best_model, metrics


def train_lightgbm(X_train, X_test, y_train, y_test):
    """Train LightGBM model."""
    logger.info("Training LightGBM")
    
    with mlflow.start_run(run_name="LightGBM"):
        # Hyperparameter tuning
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'num_leaves': [31, 50, 100]
        }
        
        lgb_model = lgb.LGBMClassifier(random_state=42, verbose=-1)
        grid_search = RandomizedSearchCV(lgb_model, param_grid, cv=5, scoring='roc_auc',
                                        n_iter=20, random_state=42, n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        
        # Predictions
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        metrics = evaluate_model(y_test, y_pred, y_pred_proba)
        
        # Log to MLflow
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metrics(metrics)
        mlflow.lightgbm.log_model(best_model, "model")
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Metrics: {metrics}")
        
        return best_model, metrics


def main():
    """Main training function."""
    # Set MLflow tracking URI
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("credit_risk_modeling")
    
    # Load processed data
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = "data/processed/processed_data.csv"
    
    if not os.path.exists(data_path):
        logger.error(f"Processed data not found at {data_path}")
        logger.info("Please run data_processing.py first to create processed data")
        sys.exit(1)
    
    df = load_processed_data(data_path)
    
    # Prepare data
    X_train, X_test, y_train, y_test, feature_cols = prepare_data(df)
    
    # Train models
    logger.info("Starting model training...")
    
    results = {}
    
    # Train Logistic Regression
    lr_model, lr_metrics = train_logistic_regression(X_train, X_test, y_train, y_test)
    results['Logistic_Regression'] = {'model': lr_model, 'metrics': lr_metrics}
    
    # Train Random Forest
    rf_model, rf_metrics = train_random_forest(X_train, X_test, y_train, y_test)
    results['Random_Forest'] = {'model': rf_model, 'metrics': rf_metrics}
    
    # Train XGBoost
    xgb_model, xgb_metrics = train_xgboost(X_train, X_test, y_train, y_test)
    results['XGBoost'] = {'model': xgb_model, 'metrics': xgb_metrics}
    
    # Train LightGBM
    lgb_model, lgb_metrics = train_lightgbm(X_train, X_test, y_train, y_test)
    results['LightGBM'] = {'model': lgb_model, 'metrics': lgb_metrics}
    
    # Find best model based on ROC-AUC
    best_model_name = max(results.keys(), key=lambda k: results[k]['metrics'].get('roc_auc', 0))
    best_model = results[best_model_name]['model']
    best_metrics = results[best_model_name]['metrics']
    
    logger.info(f"\n{'='*50}")
    logger.info("Model Comparison Summary")
    logger.info(f"{'='*50}")
    for model_name, result in results.items():
        metrics = result['metrics']
        logger.info(f"\n{model_name}:")
        logger.info(f"  ROC-AUC: {metrics.get('roc_auc', 'N/A'):.4f}")
        logger.info(f"  Accuracy: {metrics.get('accuracy', 'N/A'):.4f}")
        logger.info(f"  Precision: {metrics.get('precision', 'N/A'):.4f}")
        logger.info(f"  Recall: {metrics.get('recall', 'N/A'):.4f}")
        logger.info(f"  F1-Score: {metrics.get('f1_score', 'N/A'):.4f}")
    
    logger.info(f"\n{'='*50}")
    logger.info(f"Best Model: {best_model_name}")
    logger.info(f"ROC-AUC: {best_metrics.get('roc_auc', 'N/A'):.4f}")
    logger.info(f"{'='*50}")
    
    # Register best model in MLflow
    logger.info(f"\nRegistering best model ({best_model_name}) in MLflow Model Registry...")
    with mlflow.start_run(run_name=f"Best_Model_{best_model_name}"):
        mlflow.log_metrics(best_metrics)
        mlflow.log_param("model_type", best_model_name)
        
        # Log model based on type
        if isinstance(best_model, LogisticRegression):
            mlflow.sklearn.log_model(best_model, "model", 
                                    registered_model_name="credit_risk_model")
        elif isinstance(best_model, RandomForestClassifier):
            mlflow.sklearn.log_model(best_model, "model",
                                    registered_model_name="credit_risk_model")
        elif isinstance(best_model, xgb.XGBClassifier):
            mlflow.xgboost.log_model(best_model, "model",
                                    registered_model_name="credit_risk_model")
        elif isinstance(best_model, lgb.LGBMClassifier):
            mlflow.lightgbm.log_model(best_model, "model",
                                     registered_model_name="credit_risk_model")
    
    logger.info("Training completed successfully!")
    logger.info("View MLflow UI: mlflow ui")


if __name__ == "__main__":
    main()

