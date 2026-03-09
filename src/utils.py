# src/utils.py
import pandas as pd
import os

def load_csv(path='data/your_data.csv'):
    """Load CSV and return DataFrame. Raises helpful error if missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found at: {path}")
    return pd.read_csv(path)

def basic_clean(df):
    """Basic cleaning: normalize column names and return a copy."""
    df = df.copy()
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
    return df
