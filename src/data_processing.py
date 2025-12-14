"""
Data Processing and Feature Engineering Module

This module handles:
1. Loading and preprocessing raw transaction data
2. Creating aggregate features (RFM metrics)
3. Feature engineering (temporal, categorical encoding)
4. Creating proxy target variable using RFM clustering
5. Data transformation pipeline
"""

import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load raw transaction data from CSV file.
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        DataFrame with transaction data
    """
    logger.info(f"Loading data from {file_path}")
    df = pd.read_csv(file_path)
    logger.info(f"Loaded {len(df)} transactions")
    return df


def calculate_rfm_metrics(df: pd.DataFrame, snapshot_date: str = None) -> pd.DataFrame:
    """
    Calculate Recency, Frequency, and Monetary (RFM) metrics for each customer.
    
    Args:
        df: Transaction dataframe
        snapshot_date: Date to calculate recency from (default: max date in data)
        
    Returns:
        DataFrame with RFM metrics per CustomerId
    """
    logger.info("Calculating RFM metrics")
    
    # Convert TransactionStartTime to datetime
    df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'])
    
    # Set snapshot date
    if snapshot_date is None:
        snapshot_date = df['TransactionStartTime'].max()
    else:
        snapshot_date = pd.to_datetime(snapshot_date)
    
    # Calculate RFM metrics
    rfm = df.groupby('CustomerId').agg({
        'TransactionStartTime': lambda x: (snapshot_date - x.max()).days,  # Recency
        'TransactionId': 'count',  # Frequency
        'Amount': ['sum', 'mean', 'std']  # Monetary
    }).reset_index()
    
    # Flatten column names
    rfm.columns = ['CustomerId', 'Recency', 'Frequency', 'Monetary_Sum', 
                   'Monetary_Mean', 'Monetary_Std']
    
    # Fill NaN values in Monetary_Std (for customers with single transaction)
    rfm['Monetary_Std'] = rfm['Monetary_Std'].fillna(0)
    
    # Use absolute value for monetary metrics
    rfm['Monetary_Sum'] = rfm['Monetary_Sum'].abs()
    rfm['Monetary_Mean'] = rfm['Monetary_Mean'].abs()
    
    logger.info(f"Calculated RFM metrics for {len(rfm)} customers")
    return rfm


def create_proxy_target(rfm: pd.DataFrame, n_clusters: int = 3, random_state: int = 42) -> pd.DataFrame:
    """
    Create proxy target variable using K-Means clustering on RFM metrics.
    High-risk customers are identified as the least engaged cluster.
    
    Args:
        rfm: DataFrame with RFM metrics
        n_clusters: Number of clusters to create
        random_state: Random state for reproducibility
        
    Returns:
        DataFrame with is_high_risk column added
    """
    logger.info(f"Creating proxy target variable using {n_clusters} clusters")
    
    # Select RFM features for clustering
    rfm_features = ['Recency', 'Frequency', 'Monetary_Sum']
    X = rfm[rfm_features].copy()
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    rfm['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # Identify high-risk cluster (typically low frequency, low monetary, high recency)
    # Calculate cluster centroids to identify the least engaged cluster
    cluster_stats = rfm.groupby('Cluster')[rfm_features].mean()
    
    # High-risk cluster: highest recency (least recent), lowest frequency, lowest monetary
    # We'll use a composite score: (Recency - normalized) - (Frequency normalized) - (Monetary normalized)
    cluster_stats['Risk_Score'] = (
        cluster_stats['Recency'] / cluster_stats['Recency'].max() -
        cluster_stats['Frequency'] / cluster_stats['Frequency'].max() -
        cluster_stats['Monetary_Sum'] / cluster_stats['Monetary_Sum'].max()
    )
    
    high_risk_cluster = cluster_stats['Risk_Score'].idxmax()
    logger.info(f"Identified cluster {high_risk_cluster} as high-risk cluster")
    logger.info(f"Cluster statistics:\n{cluster_stats}")
    
    # Create binary target variable
    rfm['is_high_risk'] = (rfm['Cluster'] == high_risk_cluster).astype(int)
    
    logger.info(f"High-risk customers: {rfm['is_high_risk'].sum()} ({rfm['is_high_risk'].mean()*100:.2f}%)")
    
    return rfm


def create_aggregate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create aggregate features per customer from transaction data.
    
    Args:
        df: Transaction dataframe
        
    Returns:
        DataFrame with aggregate features per CustomerId
    """
    logger.info("Creating aggregate features")
    
    # Convert TransactionStartTime to datetime if not already
    if not pd.api.types.is_datetime64_any_dtype(df['TransactionStartTime']):
        df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'])
    
    # Aggregate features per customer
    agg_features = df.groupby('CustomerId').agg({
        'Amount': ['sum', 'mean', 'std', 'min', 'max', 'count'],
        'Value': ['sum', 'mean', 'std'],
        'TransactionId': 'count',
        'FraudResult': 'sum',  # Total fraud transactions
        'ProductCategory': lambda x: x.nunique(),  # Number of unique categories
        'ProviderId': lambda x: x.nunique(),  # Number of unique providers
        'ChannelId': lambda x: x.nunique(),  # Number of unique channels
        'CountryCode': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],  # Most common country
        'CurrencyCode': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],  # Most common currency
    }).reset_index()
    
    # Flatten column names
    agg_features.columns = ['CustomerId', 'Total_Amount', 'Avg_Amount', 'Std_Amount',
                           'Min_Amount', 'Max_Amount', 'Transaction_Count',
                           'Total_Value', 'Avg_Value', 'Std_Value',
                           'Total_Transactions', 'Fraud_Count',
                           'Unique_Categories', 'Unique_Providers', 'Unique_Channels',
                           'CountryCode', 'CurrencyCode']
    
    # Fill NaN values
    agg_features['Std_Amount'] = agg_features['Std_Amount'].fillna(0)
    agg_features['Std_Value'] = agg_features['Std_Value'].fillna(0)
    
    # Calculate additional derived features
    agg_features['Fraud_Rate'] = agg_features['Fraud_Count'] / agg_features['Transaction_Count']
    agg_features['Amount_Range'] = agg_features['Max_Amount'] - agg_features['Min_Amount']
    
    logger.info(f"Created aggregate features for {len(agg_features)} customers")
    return agg_features


def extract_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract temporal features from transaction data.
    
    Args:
        df: Transaction dataframe
        
    Returns:
        DataFrame with temporal features per CustomerId
    """
    logger.info("Extracting temporal features")
    
    # Convert TransactionStartTime to datetime if not already
    if not pd.api.types.is_datetime64_any_dtype(df['TransactionStartTime']):
        df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'])
    
    # Extract temporal components
    df['Transaction_Hour'] = df['TransactionStartTime'].dt.hour
    df['Transaction_Day'] = df['TransactionStartTime'].dt.day
    df['Transaction_Month'] = df['TransactionStartTime'].dt.month
    df['Transaction_Year'] = df['TransactionStartTime'].dt.year
    df['Transaction_DayOfWeek'] = df['TransactionStartTime'].dt.dayofweek
    df['Transaction_IsWeekend'] = df['Transaction_DayOfWeek'].isin([5, 6]).astype(int)
    
    # Aggregate temporal features per customer
    temporal_features = df.groupby('CustomerId').agg({
        'Transaction_Hour': ['mean', 'std', 'min', 'max'],
        'Transaction_Day': ['mean', 'std'],
        'Transaction_Month': ['mean', 'std', 'nunique'],
        'Transaction_Year': ['min', 'max', 'nunique'],
        'Transaction_DayOfWeek': ['mean', 'std'],
        'Transaction_IsWeekend': 'mean',
    }).reset_index()
    
    # Flatten column names
    temporal_features.columns = ['CustomerId', 'Avg_Hour', 'Std_Hour', 'Min_Hour', 'Max_Hour',
                                'Avg_Day', 'Std_Day',
                                'Avg_Month', 'Std_Month', 'Unique_Months',
                                'Min_Year', 'Max_Year', 'Unique_Years',
                                'Avg_DayOfWeek', 'Std_DayOfWeek',
                                'Weekend_Rate']
    
    # Fill NaN values
    temporal_features = temporal_features.fillna(0)
    
    logger.info(f"Extracted temporal features for {len(temporal_features)} customers")
    return temporal_features


def process_data(raw_data_path: str, output_path: str = None, 
                 snapshot_date: str = None, random_state: int = 42) -> pd.DataFrame:
    """
    Main function to process raw data into model-ready format.
    
    Args:
        raw_data_path: Path to raw transaction data CSV
        output_path: Optional path to save processed data
        snapshot_date: Date to calculate recency from
        random_state: Random state for clustering
        
    Returns:
        Processed DataFrame ready for modeling
    """
    logger.info("Starting data processing pipeline")
    
    # Load raw data
    df = load_data(raw_data_path)
    
    # Calculate RFM metrics
    rfm = calculate_rfm_metrics(df, snapshot_date)
    
    # Create proxy target variable
    rfm = create_proxy_target(rfm, random_state=random_state)
    
    # Create aggregate features
    agg_features = create_aggregate_features(df)
    
    # Extract temporal features
    temporal_features = extract_temporal_features(df)
    
    # Merge all features
    processed_df = rfm.merge(agg_features, on='CustomerId', how='left')
    processed_df = processed_df.merge(temporal_features, on='CustomerId', how='left')
    
    # Fill any remaining NaN values
    processed_df = processed_df.fillna(0)
    
    logger.info(f"Processed data shape: {processed_df.shape}")
    logger.info(f"Features: {list(processed_df.columns)}")
    
    # Save processed data if output path provided
    if output_path:
        processed_df.to_csv(output_path, index=False)
        logger.info(f"Saved processed data to {output_path}")
    
    return processed_df


def get_feature_columns(df: pd.DataFrame) -> list:
    """
    Get list of feature columns (excluding CustomerId and target variable).
    
    Args:
        df: Processed dataframe
        
    Returns:
        List of feature column names
    """
    exclude_cols = ['CustomerId', 'is_high_risk', 'Cluster']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    return feature_cols


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python data_processing.py <raw_data_path> [output_path]")
        sys.exit(1)
    
    raw_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "data/processed/processed_data.csv"
    
    processed_data = process_data(raw_path, output_path)
    print(f"\nProcessed data saved to {output_path}")
    print(f"Shape: {processed_data.shape}")
    print(f"\nFirst few rows:")
    print(processed_data.head())


