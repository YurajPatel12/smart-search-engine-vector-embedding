import os
import pandas as pd

DEFAULT_PATH = os.path.join('data', 'documents.csv')
REQUIRED_COLS = ['id', 'title', 'category', 'content']

def safe_read_csv(path):
    return pd.read_csv(path)

def load_default_dataset():
    if not os.path.exists(DEFAULT_PATH):
        raise FileNotFoundError(f"Dataset not found at data/documents.csv. Please copy from C:\\Users\\David\\Desktop\\E170\\documents.csv to data/documents.csv")
    df = safe_read_csv(DEFAULT_PATH)
    return clean_dataset(df)

def load_uploaded_dataset(uploaded_file):
    df = pd.read_csv(uploaded_file)
    return clean_dataset(df)

def validate_dataset(df):
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return True

def clean_dataset(df):
    if df is None or df.empty:
        return pd.DataFrame(columns=REQUIRED_COLS)
    # Ensure required columns
    validate_dataset(df)
    df = df[REQUIRED_COLS].copy()
    df = df.dropna(subset=['content']).reset_index(drop=True)
    for c in ['title', 'category', 'content']:
        df[c] = df[c].astype(str).fillna("")
    return df
