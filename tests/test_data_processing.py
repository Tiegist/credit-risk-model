"""
Unit Tests for Data Processing Module
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing import (
    calculate_rfm_metrics,
    create_proxy_target,
    create_aggregate_features,
    extract_temporal_features,
    get_feature_columns
)


@pytest.fixture
def sample_transaction_data():
    """Create sample transaction data for testing."""
    np.random.seed(42)
    n_transactions = 100
    n_customers = 10
    
    data = {
        'TransactionId': range(1, n_transactions + 1),
        'CustomerId': np.random.choice(range(1, n_customers + 1), n_transactions),
        'Amount': np.random.normal(100, 50, n_transactions),
        'Value': np.abs(np.random.normal(100, 50, n_transactions)),
        'TransactionStartTime': pd.date_range(
            start='2024-01-01',
            periods=n_transactions,
            freq='D'
        ),
        'ProductCategory': np.random.choice(['A', 'B', 'C'], n_transactions),
        'ProviderId': np.random.choice([1, 2, 3], n_transactions),
        'ChannelId': np.random.choice([1, 2, 3], n_transactions),
        'CountryCode': np.random.choice([1, 2], n_transactions),
        'CurrencyCode': np.random.choice(['USD', 'EUR'], n_transactions),
        'FraudResult': np.random.choice([0, 1], n_transactions, p=[0.9, 0.1])
    }
    
    return pd.DataFrame(data)


def test_calculate_rfm_metrics(sample_transaction_data):
    """Test RFM metrics calculation."""
    rfm = calculate_rfm_metrics(sample_transaction_data)
    
    # Check that RFM dataframe has correct columns
    assert 'CustomerId' in rfm.columns
    assert 'Recency' in rfm.columns
    assert 'Frequency' in rfm.columns
    assert 'Monetary_Sum' in rfm.columns
    assert 'Monetary_Mean' in rfm.columns
    assert 'Monetary_Std' in rfm.columns
    
    # Check that all customers are included
    unique_customers = sample_transaction_data['CustomerId'].nunique()
    assert len(rfm) == unique_customers
    
    # Check that Recency is non-negative
    assert (rfm['Recency'] >= 0).all()
    
    # Check that Frequency is positive
    assert (rfm['Frequency'] > 0).all()
    
    # Check that Monetary values are non-negative
    assert (rfm['Monetary_Sum'] >= 0).all()
    assert (rfm['Monetary_Mean'] >= 0).all()


def test_create_proxy_target(sample_transaction_data):
    """Test proxy target variable creation."""
    rfm = calculate_rfm_metrics(sample_transaction_data)
    rfm_with_target = create_proxy_target(rfm, n_clusters=3, random_state=42)
    
    # Check that target column exists
    assert 'is_high_risk' in rfm_with_target.columns
    assert 'Cluster' in rfm_with_target.columns
    
    # Check that target is binary
    assert set(rfm_with_target['is_high_risk'].unique()).issubset({0, 1})
    
    # Check that at least one cluster is identified as high-risk
    assert rfm_with_target['is_high_risk'].sum() > 0
    
    # Check that not all customers are high-risk
    assert rfm_with_target['is_high_risk'].sum() < len(rfm_with_target)


def test_create_aggregate_features(sample_transaction_data):
    """Test aggregate feature creation."""
    agg_features = create_aggregate_features(sample_transaction_data)
    
    # Check that required columns exist
    required_cols = [
        'CustomerId', 'Total_Amount', 'Avg_Amount', 'Transaction_Count',
        'Fraud_Count', 'Unique_Categories'
    ]
    for col in required_cols:
        assert col in agg_features.columns, f"Missing column: {col}"
    
    # Check that all customers are included
    unique_customers = sample_transaction_data['CustomerId'].nunique()
    assert len(agg_features) == unique_customers
    
    # Check that Transaction_Count matches actual transactions
    for customer_id in agg_features['CustomerId']:
        customer_transactions = sample_transaction_data[
            sample_transaction_data['CustomerId'] == customer_id
        ]
        expected_count = len(customer_transactions)
        actual_count = agg_features[
            agg_features['CustomerId'] == customer_id
        ]['Transaction_Count'].iloc[0]
        assert actual_count == expected_count


def test_extract_temporal_features(sample_transaction_data):
    """Test temporal feature extraction."""
    temporal_features = extract_temporal_features(sample_transaction_data)
    
    # Check that required columns exist
    required_cols = [
        'CustomerId', 'Avg_Hour', 'Std_Hour', 'Avg_Day',
        'Avg_Month', 'Weekend_Rate'
    ]
    for col in required_cols:
        assert col in temporal_features.columns, f"Missing column: {col}"
    
    # Check that all customers are included
    unique_customers = sample_transaction_data['CustomerId'].nunique()
    assert len(temporal_features) == unique_customers
    
    # Check that Weekend_Rate is between 0 and 1
    assert (temporal_features['Weekend_Rate'] >= 0).all()
    assert (temporal_features['Weekend_Rate'] <= 1).all()


def test_get_feature_columns(sample_transaction_data):
    """Test feature column extraction."""
    # Create a processed-like dataframe
    rfm = calculate_rfm_metrics(sample_transaction_data)
    rfm_with_target = create_proxy_target(rfm)
    agg_features = create_aggregate_features(sample_transaction_data)
    
    processed_df = rfm_with_target.merge(agg_features, on='CustomerId', how='left')
    
    feature_cols = get_feature_columns(processed_df)
    
    # Check that CustomerId is not in feature columns
    assert 'CustomerId' not in feature_cols
    
    # Check that target variable is not in feature columns
    assert 'is_high_risk' not in feature_cols
    assert 'Cluster' not in feature_cols
    
    # Check that other columns are included
    assert len(feature_cols) > 0


def test_rfm_metrics_with_single_transaction():
    """Test RFM calculation with customers having single transaction."""
    data = pd.DataFrame({
        'TransactionId': [1, 2, 3],
        'CustomerId': [1, 2, 3],
        'Amount': [100, 200, 300],
        'Value': [100, 200, 300],
        'TransactionStartTime': pd.date_range('2024-01-01', periods=3, freq='D'),
        'ProductCategory': ['A', 'B', 'C'],
        'ProviderId': [1, 2, 3],
        'ChannelId': [1, 2, 3],
        'CountryCode': [1, 2, 3],
        'CurrencyCode': ['USD', 'USD', 'USD'],
        'FraudResult': [0, 0, 0]
    })
    
    rfm = calculate_rfm_metrics(data)
    
    # Check that Monetary_Std is filled (should be 0 for single transaction)
    assert (rfm['Monetary_Std'].fillna(-1) >= 0).all()
    
    # Check that Frequency is 1 for all
    assert (rfm['Frequency'] == 1).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


