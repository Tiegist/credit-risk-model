"""
FastAPI Application for Credit Risk Model

This API provides endpoints for:
- Health check
- Single customer prediction
- Batch predictions
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import mlflow
import mlflow.pyfunc
import pandas as pd
import numpy as np
import logging
import os
from typing import List

from src.api.pydantic_models import (
    CustomerFeatures,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Credit Risk Model API",
    description="API for predicting credit risk probability using ML models",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model variable
model = None


def load_model():
    """Load model from MLflow registry."""
    global model
    if model is None:
        logger.info("Loading model from MLflow...")
        mlflow.set_tracking_uri("file:./mlruns")
        
        try:
            # Try to load from Production stage
            model = mlflow.pyfunc.load_model("models:/credit_risk_model/Production")
            logger.info("Model loaded from Production stage")
        except Exception as e:
            logger.warning(f"Could not load from Production: {e}")
            try:
                # Try to load latest version
                model = mlflow.pyfunc.load_model("models:/credit_risk_model/latest")
                logger.info("Model loaded from latest version")
            except Exception as e2:
                logger.error(f"Failed to load model: {e2}")
                raise HTTPException(
                    status_code=500,
                    detail="Model not found. Please train a model first."
                )
    return model


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    try:
        load_model()
        logger.info("API started successfully")
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")
        logger.warning("Model will be loaded on first prediction request")


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "message": "Credit Risk Model API is running",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    """Detailed health check."""
    try:
        model = load_model()
        return {
            "status": "healthy",
            "model_loaded": model is not None,
            "message": "API and model are ready"
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "error": str(e)
        }


@app.post("/predict", response_model=PredictionResponse)
async def predict(customer: CustomerFeatures):
    """
    Predict credit risk for a single customer.
    
    Args:
        customer: Customer features
        
    Returns:
        Risk prediction, probability, and credit score
    """
    try:
        model = load_model()
        
        # Convert Pydantic model to DataFrame
        customer_dict = customer.dict()
        df = pd.DataFrame([customer_dict])
        
        # Fill NaN values
        df = df.fillna(0)
        
        # Handle categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            # Fit on the column (even if single value)
            unique_vals = df[col].unique()
            le.fit(unique_vals)
            df[col] = le.transform(df[col])
        
        # Make prediction
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0, 1]
        
        # Calculate credit score
        credit_score = (1 - probability) * 1000
        
        return PredictionResponse(
            risk_prediction=int(prediction),
            risk_probability=float(probability),
            credit_score=float(credit_score)
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict credit risk for multiple customers in batch.
    
    Args:
        request: Batch prediction request with list of customers
        
    Returns:
        Batch prediction results
    """
    try:
        model = load_model()
        
        # Convert list of Pydantic models to DataFrame
        customers_dict = [customer.dict() for customer in request.customers]
        df = pd.DataFrame(customers_dict)
        
        # Fill NaN values
        df = df.fillna(0)
        
        # Handle categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            unique_vals = df[col].unique()
            le.fit(unique_vals)
            df[col] = le.transform(df[col])
        
        # Make predictions
        predictions = model.predict(df)
        probabilities = model.predict_proba(df)[:, 1]
        credit_scores = (1 - probabilities) * 1000
        
        # Create response
        prediction_responses = [
            PredictionResponse(
                risk_prediction=int(pred),
                risk_probability=float(prob),
                credit_score=float(score)
            )
            for pred, prob, score in zip(predictions, probabilities, credit_scores)
        ]
        
        high_risk_count = int(predictions.sum())
        low_risk_count = len(predictions) - high_risk_count
        
        return BatchPredictionResponse(
            predictions=prediction_responses,
            total_customers=len(prediction_responses),
            high_risk_count=high_risk_count,
            low_risk_count=low_risk_count
        )
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


