"""
Decision Tree Model for Drug Candidate Ranking
================================================
Trains a Decision Tree regressor on molecular features to predict DrugScore.
Uses this model to:
  1. Rank molecules from the disease dataset (Round 1)
  2. Rank newly generated molecules (Round 2)

If the dataset is too small for a train/test split, the model trains on all data.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # non-interactive backend

from src.feature_extraction import feature_columns


class DrugDecisionTree:
    """
    Wraps a DecisionTreeRegressor for drug candidate scoring.
    Predicts a composite DrugScore from molecular features.
    """

    def __init__(self, max_depth: int = 5, random_state: int = 42):
        self.max_depth    = max_depth
        self.random_state = random_state
        self.model        = DecisionTreeRegressor(
            max_depth=max_depth, random_state=random_state, min_samples_leaf=2
        )
        self.scaler       = MinMaxScaler()
        self.feature_cols = None
        self.is_fitted    = False

    def fit(self, df: pd.DataFrame, verbose: bool = True) -> dict:
        """
        Train the decision tree on a feature DataFrame.
        Returns a dict with training metrics.
        """
        cols = [c for c in feature_columns() if c in df.columns]
        self.feature_cols = cols
        X = df[cols].values
        y = df["DrugScore"].values

        X_scaled = self.scaler.fit_transform(X)

        metrics = {}
        if len(df) >= 10:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_scaled, y, test_size=0.2, random_state=self.random_state
            )
            self.model.fit(X_tr, y_tr)
            y_pred = self.model.predict(X_te)
            metrics["test_rmse"] = round(np.sqrt(mean_squared_error(y_te, y_pred)), 3)
            metrics["test_r2"]   = round(r2_score(y_te, y_pred), 3)
            cv_scores = cross_val_score(
                self.model, X_scaled, y, cv=min(5, len(df)), scoring="r2"
            )
            metrics["cv_r2_mean"] = round(cv_scores.mean(), 3)
            metrics["cv_r2_std"]  = round(cv_scores.std(), 3)
        else:
            # Small dataset: train on all
            self.model.fit(X_scaled, y)
            metrics["note"] = "Trained on all data (dataset < 10 molecules)"

        self.is_fitted = True

        if verbose:
            print("\n=== Decision Tree Training ===")
            print(f"  Features : {cols}")
            print(f"  Max Depth: {self.max_depth}")
            for k, v in metrics.items():
                print(f"  {k}: {v}")

        return metrics

    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        """Predict DrugScore for a DataFrame of molecules."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet. Call fit() first.")
        cols = [c for c in self.feature_cols if c in df.columns]
        X = df[cols].values
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def rank_molecules(self, df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
        """
        Score all molecules in df and return the top_n ranked by predicted DrugScore.
        Adds a 'PredictedScore' column.
        """
        df = df.copy()
        df["PredictedScore"] = self.predict_score(df)
        ranked = df.sort_values("PredictedScore", ascending=False).reset_index(drop=True)
        ranked["Rank"] = ranked.index + 1
        if top_n:
            return ranked.head(top_n)
        return ranked

    def get_best_molecule(self, df: pd.DataFrame) -> pd.Series:
        """Returns the single best molecule (highest predicted score)."""
        ranked = self.rank_molecules(df, top_n=1)
        return ranked.iloc[0]

    def print_tree_rules(self):
        """Print human-readable decision tree rules."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet.")
        rules = export_text(self.model, feature_names=self.feature_cols)
        print("\n=== Decision Tree Rules ===")
        print(rules)

    def feature_importance_plot(self, save_path: str = None) -> dict:
        """
        Plot and return feature importances.
        Saves plot to save_path if provided.
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet.")

        importances = self.model.feature_importances_
        importance_dict = dict(zip(self.feature_cols, importances.round(4)))
        sorted_imp = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)

        # Plot
        names  = [x[0] for x in sorted_imp]
        values = [x[1] for x in sorted_imp]

        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.barh(names[::-1], values[::-1], color="steelblue")
        ax.set_xlabel("Feature Importance")
        ax.set_title("Decision Tree Feature Importances")
        ax.bar_label(bars, fmt="%.3f", padding=3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[DT] Feature importance plot saved to {save_path}")
        plt.close()

        return importance_dict
