"""
Pydantic Models for API Request/Response Validation
"""

from pydantic import BaseModel, Field
from typing import Optional, List
import numpy as np


class CustomerFeatures(BaseModel):
    """Customer feature model for prediction requests."""
    
    # RFM Features
    Recency: float = Field(..., description="Days since last transaction")
    Frequency: float = Field(..., description="Number of transactions")
    Monetary_Sum: float = Field(..., description="Total transaction amount")
    Monetary_Mean: Optional[float] = Field(None, description="Average transaction amount")
    Monetary_Std: Optional[float] = Field(None, description="Standard deviation of transaction amounts")
    
    # Aggregate Features
    Total_Amount: Optional[float] = Field(None, description="Total amount")
    Avg_Amount: Optional[float] = Field(None, description="Average amount")
    Std_Amount: Optional[float] = Field(None, description="Standard deviation of amounts")
    Min_Amount: Optional[float] = Field(None, description="Minimum amount")
    Max_Amount: Optional[float] = Field(None, description="Maximum amount")
    Transaction_Count: Optional[float] = Field(None, description="Number of transactions")
    Total_Value: Optional[float] = Field(None, description="Total value")
    Avg_Value: Optional[float] = Field(None, description="Average value")
    Std_Value: Optional[float] = Field(None, description="Standard deviation of values")
    Total_Transactions: Optional[float] = Field(None, description="Total transactions")
    Fraud_Count: Optional[float] = Field(None, description="Number of fraud transactions")
    Unique_Categories: Optional[float] = Field(None, description="Number of unique product categories")
    Unique_Providers: Optional[float] = Field(None, description="Number of unique providers")
    Unique_Channels: Optional[float] = Field(None, description="Number of unique channels")
    CountryCode: Optional[str] = Field(None, description="Country code")
    CurrencyCode: Optional[str] = Field(None, description="Currency code")
    Fraud_Rate: Optional[float] = Field(None, description="Fraud rate")
    Amount_Range: Optional[float] = Field(None, description="Amount range")
    
    # Temporal Features
    Avg_Hour: Optional[float] = Field(None, description="Average transaction hour")
    Std_Hour: Optional[float] = Field(None, description="Standard deviation of transaction hours")
    Min_Hour: Optional[float] = Field(None, description="Minimum transaction hour")
    Max_Hour: Optional[float] = Field(None, description="Maximum transaction hour")
    Avg_Day: Optional[float] = Field(None, description="Average transaction day")
    Std_Day: Optional[float] = Field(None, description="Standard deviation of transaction days")
    Avg_Month: Optional[float] = Field(None, description="Average transaction month")
    Std_Month: Optional[float] = Field(None, description="Standard deviation of transaction months")
    Unique_Months: Optional[float] = Field(None, description="Number of unique months")
    Min_Year: Optional[float] = Field(None, description="Minimum transaction year")
    Max_Year: Optional[float] = Field(None, description="Maximum transaction year")
    Unique_Years: Optional[float] = Field(None, description="Number of unique years")
    Avg_DayOfWeek: Optional[float] = Field(None, description="Average day of week")
    Std_DayOfWeek: Optional[float] = Field(None, description="Standard deviation of day of week")
    Weekend_Rate: Optional[float] = Field(None, description="Weekend transaction rate")
    
    class Config:
        schema_extra = {
            "example": {
                "Recency": 30,
                "Frequency": 10,
                "Monetary_Sum": 5000.0,
                "Monetary_Mean": 500.0,
                "Monetary_Std": 100.0,
                "Total_Amount": 5000.0,
                "Avg_Amount": 500.0,
                "Transaction_Count": 10,
                "Fraud_Count": 0,
                "Unique_Categories": 3,
                "Weekend_Rate": 0.3
            }
        }


class PredictionResponse(BaseModel):
    """Response model for prediction endpoint."""
    
    risk_prediction: int = Field(..., description="Binary risk prediction (0=low risk, 1=high risk)")
    risk_probability: float = Field(..., description="Probability of being high-risk (0-1)")
    credit_score: float = Field(..., description="Credit score (0-1000, higher is better)")
    
    class Config:
        schema_extra = {
            "example": {
                "risk_prediction": 0,
                "risk_probability": 0.15,
                "credit_score": 850.0
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions."""
    
    customers: List[CustomerFeatures] = Field(..., description="List of customer features")


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_customers: int = Field(..., description="Total number of customers")
    high_risk_count: int = Field(..., description="Number of high-risk customers")
    low_risk_count: int = Field(..., description="Number of low-risk customers")


