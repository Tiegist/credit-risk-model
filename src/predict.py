"""
Prediction Script

This script loads a trained model and makes predictions on new data.
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import logging
import sys
import os

from src.data_processing import process_data, get_feature_columns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_model(model_name: str = "credit_risk_model", stage: str = "Production"):
    """
    Load model from MLflow Model Registry.
    
    Args:
        model_name: Name of the registered model
        stage: Model stage (Production, Staging, etc.)
        
    Returns:
        Loaded model
    """
    logger.info(f"Loading model {model_name} from stage {stage}")
    
    mlflow.set_tracking_uri("file:./mlruns")
    
    try:
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/{stage}")
        logger.info("Model loaded successfully")
        return model
    except Exception as e:
        logger.warning(f"Could not load model from registry: {e}")
        logger.info("Trying to load latest model version...")
        try:
            model = mlflow.pyfunc.load_model(f"models:/{model_name}/latest")
            logger.info("Model loaded successfully")
            return model
        except Exception as e2:
            logger.error(f"Failed to load model: {e2}")
            raise


def predict_risk(model, customer_data: pd.DataFrame) -> pd.DataFrame:
    """
    Make risk predictions for customer data.
    
    Args:
        model: Trained model
        customer_data: DataFrame with customer features
        
    Returns:
        DataFrame with predictions and probabilities
    """
    logger.info(f"Making predictions for {len(customer_data)} customers")
    
    # Get predictions
    predictions = model.predict(customer_data)
    probabilities = model.predict_proba(customer_data)[:, 1]
    
    # Create results dataframe
    results = customer_data.copy()
    results['risk_prediction'] = predictions
    results['risk_probability'] = probabilities
    
    # Calculate credit score (0-1000 scale, higher is better)
    # Risk probability is probability of being high-risk, so we invert it
    results['credit_score'] = (1 - probabilities) * 1000
    
    return results


def main():
    """Main prediction function."""
    if len(sys.argv) < 2:
        print("Usage: python predict.py <input_data_path> [output_path]")
        print("  input_data_path: Path to CSV file with customer data")
        print("  output_path: Optional path to save predictions")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "predictions.csv"
    
    # Load model
    model = load_model()
    
    # Load and process input data
    logger.info(f"Loading data from {input_path}")
    df = pd.read_csv(input_path)
    
    # If raw transaction data, process it first
    if 'TransactionId' in df.columns:
        logger.info("Detected raw transaction data, processing...")
        df = process_data(input_path)
    
    # Get feature columns
    feature_cols = get_feature_columns(df)
    customer_data = df[feature_cols].copy()
    
    # Handle categorical columns
    categorical_cols = customer_data.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        customer_data[col] = le.fit_transform(customer_data[col].astype(str))
    
    # Fill NaN values
    customer_data = customer_data.fillna(0)
    
    # Make predictions
    results = predict_risk(model, customer_data)
    
    # Save results
    results.to_csv(output_path, index=False)
    logger.info(f"Predictions saved to {output_path}")
    
    # Print summary
    print(f"\n{'='*50}")
    print("Prediction Summary")
    print(f"{'='*50}")
    print(f"Total customers: {len(results)}")
    print(f"High-risk predictions: {results['risk_prediction'].sum()}")
    print(f"Low-risk predictions: {(results['risk_prediction'] == 0).sum()}")
    print(f"\nAverage credit score: {results['credit_score'].mean():.2f}")
    print(f"Min credit score: {results['credit_score'].min():.2f}")
    print(f"Max credit score: {results['credit_score'].max():.2f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()


