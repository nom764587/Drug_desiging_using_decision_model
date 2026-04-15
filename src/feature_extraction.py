"""
Molecular Feature Extraction
=============================
Extracts physicochemical and drug-likeness descriptors from SMILES strings.

Features extracted:
- MW       : Molecular Weight
- LogP     : Lipophilicity (Wildman-Crippen)
- HBD      : Hydrogen Bond Donors
- HBA      : Hydrogen Bond Acceptors
- TPSA     : Topological Polar Surface Area
- RotBonds : Number of Rotatable Bonds
- NumRings : Total Ring Count
- ArRings  : Aromatic Ring Count
- HeavyAtoms: Heavy atom count
- QED      : Quantitative Estimate of Drug-likeness (0-1)
- Lipinski : Lipinski Rule-of-5 compliance (0 or 1)
- DrugScore: Composite drug quality score (0-100)
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, rdMolDescriptors, Lipinski


def lipinski_compliance(mol) -> int:
    """
    Check Lipinski Rule-of-5:
      MW <= 500, LogP <= 5, HBD <= 5, HBA <= 10
    Returns 1 if all rules pass, 0 otherwise.
    """
    mw   = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd  = Lipinski.NumHDonors(mol)
    hba  = Lipinski.NumHAcceptors(mol)
    violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    return 1 if violations == 0 else 0


def compute_drug_score(features: dict) -> float:
    """
    Composite drug score (0-100) combining:
      - QED (weight: 40%)
      - Lipinski compliance (weight: 30%)
      - TPSA penalty: penalize if TPSA > 140 (weight: 15%)
      - RotBond penalty: penalize if RotBonds > 10 (weight: 15%)
    """
    qed_score     = features["QED"] * 40
    lip_score     = features["Lipinski"] * 30
    tpsa_score    = max(0, (140 - features["TPSA"]) / 140) * 15
    rot_score     = max(0, (10 - features["RotBonds"]) / 10) * 15
    return round(qed_score + lip_score + tpsa_score + rot_score, 2)


def extract_features(smiles: str) -> dict | None:
    """
    Extract all molecular features for a given SMILES string.
    Returns None if the SMILES is invalid.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    features = {
        "SMILES"    : smiles,
        "MW"        : round(Descriptors.MolWt(mol), 2),
        "LogP"      : round(Descriptors.MolLogP(mol), 2),
        "HBD"       : Lipinski.NumHDonors(mol),
        "HBA"       : Lipinski.NumHAcceptors(mol),
        "TPSA"      : round(Descriptors.TPSA(mol), 2),
        "RotBonds"  : rdMolDescriptors.CalcNumRotatableBonds(mol),
        "NumRings"  : rdMolDescriptors.CalcNumRings(mol),
        "ArRings"   : rdMolDescriptors.CalcNumAromaticRings(mol),
        "HeavyAtoms": mol.GetNumHeavyAtoms(),
        "QED"       : round(QED.qed(mol), 4),
        "Lipinski"  : lipinski_compliance(mol),
    }
    features["DrugScore"] = compute_drug_score(features)
    return features


def extract_features_batch(smiles_list: list, names: list = None) -> pd.DataFrame:
    """
    Extract features for a list of SMILES.
    Returns a DataFrame with all features.
    Invalid SMILES are silently dropped.
    """
    records = []
    for i, smi in enumerate(smiles_list):
        feat = extract_features(smi)
        if feat is not None:
            if names and i < len(names):
                feat["name"] = names[i]
            records.append(feat)

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def feature_columns() -> list:
    """Returns the list of numeric feature column names used for ML."""
    return ["MW", "LogP", "HBD", "HBA", "TPSA", "RotBonds", "NumRings", "ArRings", "HeavyAtoms", "QED"]


def print_feature_summary(df: pd.DataFrame):
    """Print a summary of features for all molecules."""
    print("\n=== Feature Summary ===")
    print(df[feature_columns() + ["Lipinski", "DrugScore"]].describe().round(2).to_string())
    print(f"\nLipinski compliant: {df['Lipinski'].sum()} / {len(df)}")
    print(f"Avg QED: {df['QED'].mean():.3f}  |  Avg DrugScore: {df['DrugScore'].mean():.2f}")
