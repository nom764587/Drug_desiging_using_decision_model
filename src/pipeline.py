"""
Drug Design Pipeline
=====================
Orchestrates the full two-round drug discovery workflow:

  ┌─────────────────────────────────────────────────────┐
  │  ROUND 1: Score known molecules                     │
  │  ─────────────────────────────────────────────────  │
  │  1. Load disease-specific dataset                   │
  │  2. Extract molecular features                      │
  │  3. Train Decision Tree on features vs DrugScore    │
  │  4. Rank molecules → pick Top-K best candidates     │
  └──────────────────────┬──────────────────────────────┘
                         │
                         ▼
  ┌─────────────────────────────────────────────────────┐
  │  GENERATION: Create novel molecule candidates       │
  │  ─────────────────────────────────────────────────  │
  │  5. Use best molecule as seed                       │
  │  6. Mutation engine → analogs                       │
  │  7. Optional LSTM generation on disease SMILES      │
  │  8. Filter by validity, Lipinski, Tanimoto sim.     │
  └──────────────────────┬──────────────────────────────┘
                         │
                         ▼
  ┌─────────────────────────────────────────────────────┐
  │  ROUND 2: Score generated molecules                 │
  │  ─────────────────────────────────────────────────  │
  │  9.  Extract features for generated molecules       │
  │  10. Apply same Decision Tree to score them         │
  │  11. Rank → return final best drug candidates       │
  └─────────────────────────────────────────────────────┘
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader        import load_disease_with_features
from src.feature_extraction import extract_features_batch, feature_columns
from src.decision_tree_model import DrugDecisionTree
from src.generative_model   import generate_analogs, LSTMGenerator


class DrugDesignPipeline:

    def __init__(
        self,
        disease: str,
        top_k_round1: int = 5,
        n_generated: int = 30,
        top_k_round2: int = 5,
        use_lstm: bool = False,
        output_dir: str = "outputs",
        random_seed: int = 42,
    ):
        self.disease      = disease
        self.top_k_round1 = top_k_round1
        self.n_generated  = n_generated
        self.top_k_round2 = top_k_round2
        self.use_lstm     = use_lstm
        self.output_dir   = output_dir
        self.random_seed  = random_seed

        os.makedirs(output_dir, exist_ok=True)

        self.dt_model         = DrugDecisionTree(max_depth=5, random_state=random_seed)
        self.lstm_generator   = LSTMGenerator() if use_lstm else None

        # Results stored here after run()
        self.dataset_df       = None
        self.round1_top       = None
        self.generated_smiles = []
        self.generated_df     = None
        self.round2_top       = None

    # ──────────────────────────────────────────────────────────
    # Round 1
    # ──────────────────────────────────────────────────────────

    def _round1(self):
        print("\n" + "="*60)
        print(f"  ROUND 1 — Disease: {self.disease.upper()}")
        print("="*60)

        # Load dataset with features
        df = load_disease_with_features(self.disease)
        self.dataset_df = df

        # Train decision tree
        metrics = self.dt_model.fit(df, verbose=True)

        # Rank and pick top-K
        top_k = self.dt_model.rank_molecules(df, top_n=self.top_k_round1)
        self.round1_top = top_k

        print(f"\n[Round 1] Top {self.top_k_round1} molecules:")
        display_cols = ["name", "SMILES", "MW", "LogP", "QED",
                        "Lipinski", "DrugScore", "PredictedScore"]
        display_cols = [c for c in display_cols if c in top_k.columns]
        print(top_k[display_cols].to_string(index=False))

        # Save feature importance plot
        imp_path = os.path.join(self.output_dir, f"{self.disease}_feature_importance.png")
        self.dt_model.feature_importance_plot(save_path=imp_path)

        return top_k

    # ──────────────────────────────────────────────────────────
    # Generation
    # ──────────────────────────────────────────────────────────

    def _generate(self):
        print("\n" + "="*60)
        print("  GENERATION — Novel Molecule Candidates")
        print("="*60)

        best_smiles   = self.round1_top.iloc[0]["SMILES"]
        partner_smiles = self.round1_top["SMILES"].tolist()[1:]

        print(f"[Generator] Seed molecule: {best_smiles}")

        # Mutation-based generation
        generated = generate_analogs(
            seed_smiles    = best_smiles,
            n_molecules    = self.n_generated,
            partner_smiles = partner_smiles,
            random_seed    = self.random_seed,
        )

        # LSTM-based generation (optional)
        if self.use_lstm and self.lstm_generator is not None:
            all_smiles = self.dataset_df["SMILES"].tolist()
            print("[LSTM] Training on disease dataset SMILES...")
            self.lstm_generator.train(all_smiles, epochs=60, verbose=True)
            lstm_generated = self.lstm_generator.generate(n_molecules=20)
            generated += lstm_generated

        self.generated_smiles = list(set(generated))
        print(f"[Generator] Total unique generated molecules: {len(self.generated_smiles)}")
        return self.generated_smiles

    # ──────────────────────────────────────────────────────────
    # Round 2
    # ──────────────────────────────────────────────────────────

    def _round2(self):
        print("\n" + "="*60)
        print("  ROUND 2 — Rank Generated Molecules")
        print("="*60)

        if not self.generated_smiles:
            print("[Round 2] No generated molecules to evaluate.")
            return None

        # Extract features for generated molecules
        gen_df = extract_features_batch(self.generated_smiles)
        if gen_df.empty:
            print("[Round 2] All generated SMILES were invalid.")
            return None

        gen_df = gen_df.rename(columns={"SMILES": "SMILES"})
        self.generated_df = gen_df

        # Score using the SAME decision tree trained in Round 1
        top_k = self.dt_model.rank_molecules(gen_df, top_n=self.top_k_round2)
        self.round2_top = top_k

        print(f"\n[Round 2] Top {self.top_k_round2} generated molecules:")
        display_cols = ["SMILES", "MW", "LogP", "HBD", "HBA",
                        "TPSA", "QED", "Lipinski", "DrugScore", "PredictedScore"]
        display_cols = [c for c in display_cols if c in top_k.columns]
        print(top_k[display_cols].to_string(index=False))

        return top_k

    # ──────────────────────────────────────────────────────────
    # Full pipeline
    # ──────────────────────────────────────────────────────────

    def run(self) -> dict:
        """
        Execute the complete drug design pipeline.
        Returns a dict with all results.
        """
        # Round 1
        self._round1()

        # Generation
        self._generate()

        # Round 2
        self._round2()

        # Summary report
        self._print_summary()
        self._save_results()

        return {
            "disease"         : self.disease,
            "dataset_df"      : self.dataset_df,
            "round1_top"      : self.round1_top,
            "generated_smiles": self.generated_smiles,
            "generated_df"    : self.generated_df,
            "round2_top"      : self.round2_top,
        }

    # ──────────────────────────────────────────────────────────
    # Reporting
    # ──────────────────────────────────────────────────────────

    def _print_summary(self):
        print("\n" + "="*60)
        print("  FINAL SUMMARY")
        print("="*60)

        if self.round1_top is not None:
            best1 = self.round1_top.iloc[0]
            print(f"\n[Round 1] Best molecule from dataset:")
            name = best1.get("name", "Unknown")
            print(f"  Name  : {name}")
            print(f"  SMILES: {best1['SMILES']}")
            print(f"  MW={best1['MW']}  LogP={best1['LogP']}  "
                  f"QED={best1['QED']:.3f}  Score={best1['PredictedScore']:.2f}")

        if self.round2_top is not None and not self.round2_top.empty:
            best2 = self.round2_top.iloc[0]
            print(f"\n[Round 2] Best generated molecule:")
            print(f"  SMILES: {best2['SMILES']}")
            print(f"  MW={best2['MW']}  LogP={best2['LogP']}  "
                  f"QED={best2['QED']:.3f}  Score={best2['PredictedScore']:.2f}")
        else:
            print("\n[Round 2] No valid generated molecules found.")

    def _save_results(self):
        """Save CSV results and comparison plots to output_dir."""
        # Save round 1 results
        if self.round1_top is not None:
            path = os.path.join(self.output_dir, f"{self.disease}_round1_top.csv")
            self.round1_top.to_csv(path, index=False)
            print(f"\n[Saved] Round 1 results → {path}")

        # Save round 2 results
        if self.round2_top is not None:
            path = os.path.join(self.output_dir, f"{self.disease}_round2_top.csv")
            self.round2_top.to_csv(path, index=False)
            print(f"[Saved] Round 2 results → {path}")

        # Save comparison scatter plot
        self._comparison_plot()

    def _comparison_plot(self):
        """Plot QED vs LogP scatter for Round 1 and Round 2 candidates."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f"Drug Candidates — {self.disease.capitalize()}", fontsize=14)

        for ax, (df, title) in zip(axes, [
            (self.dataset_df,  "Dataset Molecules (All)"),
            (self.generated_df, "Generated Molecules (All)"),
        ]):
            if df is None or df.empty:
                ax.text(0.5, 0.5, "No data", ha="center", va="center")
                ax.set_title(title)
                continue

            sc = ax.scatter(
                df["LogP"], df["QED"],
                c=df["DrugScore"], cmap="RdYlGn",
                alpha=0.7, s=60, vmin=0, vmax=100
            )
            plt.colorbar(sc, ax=ax, label="DrugScore")

            # Highlight top-K
            top_df = self.round1_top if "Dataset" in title else self.round2_top
            if top_df is not None:
                ax.scatter(
                    top_df["LogP"], top_df["QED"],
                    c="blue", marker="*", s=200, zorder=5, label=f"Top-{len(top_df)}"
                )
                ax.legend()

            ax.set_xlabel("LogP (Lipophilicity)")
            ax.set_ylabel("QED (Drug-likeness)")
            ax.set_title(title)
            ax.axvline(5,  ls="--", c="red",  alpha=0.4, label="LogP≤5")
            ax.axhline(0.5, ls="--", c="blue", alpha=0.4, label="QED≥0.5")

        plt.tight_layout()
        path = os.path.join(self.output_dir, f"{self.disease}_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Saved] Comparison plot → {path}")
