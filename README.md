# AI-Powered Drug Design Pipeline 💊

A machine learning pipeline for drug discovery that combines **molecular feature extraction**, **Decision Tree ranking**, and **Generative AI** to identify and design novel drug candidates for disease-specific targets.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│              DISEASE-SPECIFIC DATASET                     │
│  (cancer / diabetes / alzheimers / malaria / tuberculosis)│
└───────────────────────┬──────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│           FEATURE EXTRACTION (RDKit)                      │
│  MW · LogP · HBD · HBA · TPSA · RotBonds ·               │
│  NumRings · ArRings · HeavyAtoms · QED · Lipinski         │
└───────────────────────┬──────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│        DECISION TREE — ROUND 1                            │
│  Train on disease dataset → predict DrugScore             │
│  Rank molecules → pick Top-K best candidates              │
└───────────────────────┬──────────────────────────────────┘
                        │
                Best Molecule (Seed)
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│         GENERATIVE AI (Mutation Engine + LSTM)            │
│  • Atom substitutions (bioisosteres)                      │
│  • Functional group additions                             │
│  • SMILES crossover with top candidates                   │
│  • Optional: char-level LSTM trained on disease SMILES    │
│  Filter: validity + Lipinski + Tanimoto similarity range  │
└───────────────────────┬──────────────────────────────────┘
                        │
            Generated Novel Molecules
                        │
                        ▼
┌──────────────────────────────────────────────────────────┐
│        DECISION TREE — ROUND 2                            │
│  Apply same trained DT to generated molecules             │
│  Rank → Final best drug candidates                        │
└──────────────────────────────────────────────────────────┘
```

---

## Features Extracted

| Feature    | Description                            | Lipinski Threshold |
|------------|----------------------------------------|--------------------|
| MW         | Molecular Weight (Da)                  | ≤ 500              |
| LogP       | Lipophilicity (Wildman-Crippen)        | ≤ 5                |
| HBD        | Hydrogen Bond Donors                   | ≤ 5                |
| HBA        | Hydrogen Bond Acceptors                | ≤ 10               |
| TPSA       | Topological Polar Surface Area (Å²)   | ≤ 140 (oral bioavailability) |
| RotBonds   | Rotatable Bonds                        | ≤ 10               |
| NumRings   | Total Ring Count                       | —                  |
| ArRings    | Aromatic Ring Count                    | —                  |
| QED        | Quantitative Drug-likeness (0–1)       | > 0.5 preferred    |

**DrugScore** = composite score (0–100) weighted sum of QED, Lipinski compliance, TPSA penalty, and rotatable bond penalty.

---

## Supported Diseases

| Disease       | Key Targets                     | Example Known Drugs        |
|---------------|---------------------------------|----------------------------|
| Cancer        | EGFR, BCR-ABL, BRAF, ER-alpha  | Imatinib, Erlotinib, Tamoxifen |
| Diabetes      | AMPK, PPAR-γ, K-ATP channels   | Metformin, Pioglitazone    |
| Alzheimers    | AChE, NMDA, BACE1, MAO         | Donepezil, Memantine, Tacrine |
| Malaria       | Heme Polymerase, DNA Gyrase    | Chloroquine, Quinine        |
| Tuberculosis  | InhA, DNA Gyrase, PncA         | Isoniazid, Ciprofloxacin    |

---

## Installation

```bash
# Create conda environment (recommended for RDKit)
conda create -n drugdesign python=3.10
conda activate drugdesign

# Install RDKit via conda
conda install -c conda-forge rdkit

# Install remaining dependencies
pip install -r requirements.txt
```

Or with pip only:
```bash
pip install rdkit scikit-learn pandas numpy matplotlib seaborn streamlit plotly torch tqdm
```

---

## Usage

### Command Line

```bash
# Basic usage
python main.py --disease cancer

# Full options
python main.py \
  --disease diabetes \
  --top-k1 5 \
  --n-gen 50 \
  --top-k2 5 \
  --output-dir results/ \
  --seed 42

# Enable LSTM generation (requires PyTorch)
python main.py --disease malaria --use-lstm

# Show decision tree rules
python main.py --disease tuberculosis --show-tree
```

### Streamlit Web UI

```bash
streamlit run app.py
```
Opens at `http://localhost:8501` with interactive controls and visualizations.

### Python API

```python
from src.pipeline import DrugDesignPipeline

pipeline = DrugDesignPipeline(
    disease      = "cancer",
    top_k_round1 = 5,
    n_generated  = 30,
    top_k_round2 = 5,
    use_lstm     = False,
    output_dir   = "outputs/",
)

results = pipeline.run()

# Access results
print(results["round1_top"])    # Top molecules from dataset
print(results["round2_top"])    # Top generated molecules
print(results["generated_df"])  # All generated molecules with features
```

---

## Output Files

After running, the `outputs/` directory contains:

```
outputs/
├── {disease}_round1_top.csv          # Top-K known molecules
├── {disease}_round2_top.csv          # Top-K generated molecules
├── {disease}_feature_importance.png  # DT feature importances
└── {disease}_comparison.png          # LogP vs QED scatter plots
```

---

## Project Structure

```
om-major-project/
├── requirements.txt
├── README.md
├── main.py                       # CLI entry point
├── app.py                        # Streamlit web UI
├── data/
│   ├── cancer.csv                # Cancer drug molecules
│   ├── diabetes.csv              # Diabetes drug molecules
│   ├── alzheimers.csv            # Alzheimer's drug molecules
│   ├── malaria.csv               # Malaria drug molecules
│   └── tuberculosis.csv          # Tuberculosis drug molecules
└── src/
    ├── __init__.py
    ├── data_loader.py            # Disease dataset loading
    ├── feature_extraction.py     # RDKit molecular descriptors
    ├── decision_tree_model.py    # DT training + ranking
    ├── generative_model.py       # SMILES mutation + LSTM
    └── pipeline.py               # Full pipeline orchestration
```

---

## Extending the Project

### Add a New Disease
1. Create `data/newdisease.csv` with columns: `smiles, name, bioactivity_score, target`
2. Add to `SUPPORTED_DISEASES` dict in `src/data_loader.py`

### Add More Molecules
Replace or extend the CSV files with data from:
- **ChEMBL**: `https://www.ebi.ac.uk/chembl/` — curated bioactivity data
- **PubChem**: `https://pubchem.ncbi.nlm.nih.gov/` — compound structures
- **BindingDB**: `https://www.bindingdb.org/` — binding affinity data

### Upgrade the Generative Model
The `LSTMGenerator` in `src/generative_model.py` can be replaced with:
- **Transformer/GPT** for SMILES (better quality, needs more data)
- **Graph VAE** (molecular graph-based generation)
- **Diffusion models** for 3D molecular generation

---

## Scientific Background

This pipeline implements a simplified version of real computational drug discovery:

1. **ADMET properties** → Lipinski's Rule-of-5 ensures oral bioavailability
2. **QED score** → multi-parameter drug-likeness metric (Bickerton et al., 2012)
3. **Bioisosteric replacements** → atom substitutions that maintain biological activity
4. **Scaffold hopping** → finding new molecular frameworks with similar activity
5. **De novo drug design** → AI-based generation of novel chemical entities

---

## License
MIT
