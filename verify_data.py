"""Quick script to verify processed data"""
import pandas as pd

df = pd.read_csv('data/processed/processed_data.csv')

print("="*50)
print("PROCESSED DATA SUMMARY")
print("="*50)
print(f"\nShape: {df.shape[0]} customers × {df.shape[1]} features")
print(f"\nTarget Variable Distribution:")
print(f"  High-risk customers: {df['is_high_risk'].sum()} ({df['is_high_risk'].mean()*100:.2f}%)")
print(f"  Low-risk customers: {(df['is_high_risk']==0).sum()} ({(df['is_high_risk']==0).mean()*100:.2f}%)")
print(f"\nFeature Count: {len([c for c in df.columns if c not in ['CustomerId', 'is_high_risk', 'Cluster']])} features")
print(f"\nSample Features:")
feature_cols = [c for c in df.columns if c not in ['CustomerId', 'is_high_risk', 'Cluster']]
print(f"  {', '.join(feature_cols[:10])}...")
print("\n" + "="*50)
print("Data is ready for model training!")
print("="*50)


