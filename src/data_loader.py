"""
Disease-Specific Data Loader
==============================
Loads and preprocesses disease-specific molecule datasets.
Supported diseases: cancer, diabetes, alzheimers, malaria, tuberculosis

Each CSV must have at minimum a 'smiles' column.
Optional columns: name, bioactivity_score, target, ic50_nm
"""

import os
import pandas as pd
from src.feature_extraction import extract_features_batch, feature_columns

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

SUPPORTED_DISEASES = {
    "cancer"       : "cancer.csv",
    "diabetes"     : "diabetes.csv",
    "alzheimers"   : "alzheimers.csv",
    "malaria"      : "malaria.csv",
    "tuberculosis" : "tuberculosis.csv",
}


def load_disease_data(disease: str) -> pd.DataFrame:
    """
    Load raw CSV for a disease. Returns DataFrame with all original columns.
    Raises ValueError if disease is not supported.
    """
    disease = disease.lower().strip()
    if disease not in SUPPORTED_DISEASES:
        raise ValueError(
            f"Disease '{disease}' not supported. "
            f"Choose from: {list(SUPPORTED_DISEASES.keys())}"
        )

    csv_path = os.path.join(DATA_DIR, SUPPORTED_DISEASES[disease])
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df["smiles"] = df["smiles"].astype(str).str.strip()
    df = df[df["smiles"] != ""].reset_index(drop=True)
    print(f"[DataLoader] Loaded {len(df)} molecules for disease: {disease}")
    return df


def load_disease_with_features(disease: str) -> pd.DataFrame:
    """
    Load raw dataset and compute molecular features.
    Returns merged DataFrame: original columns + molecular features.
    Molecules with invalid SMILES are dropped.
    """
    raw = load_disease_data(disease)
    names = raw["name"].tolist() if "name" in raw.columns else None
    feat_df = extract_features_batch(raw["smiles"].tolist(), names=names)

    if feat_df.empty:
        raise RuntimeError(f"No valid SMILES found for disease: {disease}")

    # Merge computed features with original metadata
    meta_cols = [c for c in raw.columns if c not in ["smiles", "name"]]
    raw_meta = raw.set_index("smiles")[meta_cols]
    feat_df = feat_df.set_index("SMILES").join(raw_meta, how="left").reset_index()
    feat_df = feat_df.rename(columns={"index": "SMILES"})

    print(f"[DataLoader] Feature extraction complete: {len(feat_df)} valid molecules.")
    return feat_df


def get_feature_matrix(df: pd.DataFrame):
    """
    Returns (X, y) where:
      X = numeric feature matrix (MW, LogP, etc.)
      y = DrugScore (target for decision tree)
    """
    cols = feature_columns()
    available = [c for c in cols if c in df.columns]
    X = df[available].values
    y = df["DrugScore"].values if "DrugScore" in df.columns else None
    return X, y, available
