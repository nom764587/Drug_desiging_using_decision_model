# Presentation Script — AI-Powered Drug Design Pipeline
### Two Presenters: Speaker A & Speaker B

---

## Slide 1 — Title
**Speaker A:**
Good morning/afternoon everyone. We are here to present our major project — an AI-Powered Drug Design Pipeline. This project uses machine learning to discover and design novel drug candidates for major diseases. I'll be covering the problem, objectives, and the core pipeline, and my partner will walk you through the generation engine, scientific foundation, and future scope.

---

## Slide 2 — Problem Statement
**Speaker A:**
Let's start with why this project matters. Traditional drug discovery is incredibly expensive — on average 2.6 billion dollars to bring a single drug to market. The process takes 10 to 15 years, and here's the worst part — 90% of drug candidates fail in clinical trials.

These numbers make one thing clear: we need computational approaches. AI and machine learning can rapidly screen thousands of molecular candidates in minutes rather than years. Our goal with this project is to build a complete end-to-end pipeline that automates drug candidate identification using ML techniques.

---

## Slide 3 — Project Objectives
**Speaker B:**
Thank you. Let me walk through our five core objectives. First, we analyze known disease-specific drugs by extracting 12 molecular descriptors using the RDKit chemistry library.

Second, we train a Decision Tree model to learn what makes a molecule "drug-like." Third, we generate entirely new molecules using mutation and crossover techniques — similar to how genetic algorithms work.

Fourth, we rank every candidate using a composite DrugScore that combines multiple quality metrics. And fifth, the pipeline supports five major diseases — Cancer, Diabetes, Alzheimer's, Malaria, and Tuberculosis — making it truly disease-agnostic.

---

## Slide 4 — Technology Stack
**Speaker B:**
Here's our tech stack. Python 3.10 is our primary language. RDKit handles all the molecular chemistry — converting SMILES strings into numerical features. scikit-learn powers our Decision Tree model for ranking molecules.

For the optional deep learning generation mode, we use PyTorch with an LSTM architecture. On the visualization side, we have Streamlit for our interactive web dashboard, Plotly for interactive charts, and matplotlib for static plots. pandas and numpy handle all the data processing underneath.

All of these are open-source libraries with strong community support.

---

## Slide 5 — System Architecture
**Speaker A:**
This is the heart of our project — the two-stage pipeline architecture. Let me walk you through it left to right.

We start with a disease-specific CSV dataset. This goes through feature extraction using RDKit, where we compute 12 molecular descriptors. Then in Round 1, we train a Decision Tree and use it to rank the known drugs, selecting the top-K best candidates.

The best molecule from Round 1 then seeds our Generative Engine, which creates novel molecular candidates through mutation, fragment insertion, and crossover. These generated molecules go through feature extraction again, and in Round 2, we apply the same trained model to score and rank them.

The key insight is that using the same model for both rounds ensures consistent, comparable scoring between known and generated candidates.

---

## Slide 6 — Disease Datasets
**Speaker A:**
Our pipeline supports five disease datasets. Cancer has 17 compounds targeting proteins like EGFR and BRAF — these include well-known drugs like Imatinib and Erlotinib. Diabetes has 15 compounds targeting AMPK and PPAR-gamma. Alzheimer's has 15 compounds targeting acetylcholinesterase and NMDA receptors.

Malaria has 15 compounds including chloroquine derivatives targeting heme polymerase. And Tuberculosis has 15 compounds targeting InhA and DNA Gyrase.

Each dataset follows the same CSV format with SMILES notation, compound names, bioactivity scores, protein targets, and IC50 values. This uniform format is what makes our pipeline disease-agnostic — adding a new disease is as simple as adding a new CSV file.

---

## Slide 7 — Feature Extraction
**Speaker B:**
Now let's look at the 12 molecular descriptors we extract from each molecule. These fall into three categories.

The first group is physicochemical descriptors — Molecular Weight, LogP for lipophilicity, hydrogen bond donors and acceptors, topological polar surface area, rotatable bonds, ring counts, and heavy atom count. Each of these has established thresholds from pharmaceutical research.

The second is the QED score — a quantitative estimate of drug-likeness on a 0 to 1 scale, developed by Bickerton and colleagues in 2012.

Third is the Lipinski compliance flag and our composite DrugScore, which we'll explain next.

---

## Slide 8 — DrugScore & Lipinski's Rule of Five
**Speaker B:**
The DrugScore is our composite ranking metric. It's calculated as a weighted sum: QED contributes 40% — it's the most important factor. Lipinski compliance contributes 30%. Then TPSA and rotatable bond penalties each contribute 15%.

On the right, you can see Lipinski's Rule of Five — the industry-standard filter for oral bioavailability. A drug-like molecule should have molecular weight under 500, LogP under 5, no more than 5 hydrogen bond donors, and no more than 10 acceptors. If a molecule violates more than one of these rules, it's unlikely to be orally bioavailable.

These two metrics together give us a robust way to evaluate how "drug-like" any molecule is.

---

## Slide 9 — Round 1: Scoring Known Molecules
**Speaker A:**
Here's the Round 1 workflow in five steps. Step one — we load the disease-specific dataset. Step two — we extract all 12 molecular features using RDKit. Step three — we train a Decision Tree Regressor with max depth 5, using the features to predict DrugScore.

Step four — we score every molecule in the dataset using this trained model and rank them. Step five — we select the top-K candidates, defaulting to 5.

The highlighted final step is critical because the best molecule from this round becomes the seed for our generative engine. It's essentially telling the system "find me more molecules like this one."

---

## Slide 10 — Generative Model
**Speaker B:**
The generative model is where things get exciting. We have two modes.

Mode 1 is our SMILES Mutation Engine — it's fast and requires no training. It uses three techniques: atomic substitution, where we swap atoms using bioisosteric rules — for example, replacing carbon with nitrogen or fluorine with chlorine. Fragment insertion, where we add functional groups like sulfonamides or aromatic rings. And SMILES crossover, inspired by genetic algorithms, where we combine two parent molecules to create hybrid offspring.

Mode 2 is an optional character-level LSTM built with PyTorch. It learns the grammar of SMILES strings from the disease dataset and generates novel sequences using temperature-controlled sampling. The architecture is an embedding layer followed by 2 stacked LSTM layers with 256 hidden units, feeding into a dense output layer.

---

## Slide 11 — Molecule Filtering Pipeline
**Speaker A:**
Not every generated molecule is useful, so we have a four-stage filtering pipeline. Think of it as a funnel.

First, the validity filter — we check that every generated SMILES string represents a chemically valid molecule using RDKit. Invalid molecules are discarded immediately.

Second, the Lipinski filter — only molecules that comply with the Rule of Five pass through.

Third, the similarity filter — we compute Tanimoto similarity using Morgan fingerprints. Molecules must have a minimum similarity of 0.3 to the seed molecule, ensuring they're structurally related, but a maximum of 0.85, ensuring they're sufficiently novel.

Finally, deduplication removes any identical structures. What comes out is a set of filtered, novel, drug-like candidates ready for scoring.

---

## Slide 12 — Round 2: Scoring Generated Molecules
**Speaker A:**
Round 2 follows the same logic as Round 1 but applied to generated molecules. We extract features for all generated candidates, apply the exact same Decision Tree trained in Round 1, rank by predicted score, and select the top-K best novel candidates.

The key insight here — and this is important — is that by using the same model, we ensure the scores are directly comparable. A generated molecule scoring 85 means the same thing as a known drug scoring 85. This lets us objectively compare novel candidates against established drugs.

---

## Slide 13 — Scientific Foundation
**Speaker B:**
Let me briefly cover the scientific principles our pipeline is built on. ADMET properties — absorption, distribution, metabolism, excretion, and toxicity — are the pharmacokinetic properties that determine whether a molecule can actually become a drug.

Lipinski's Rule of Five, which we discussed, is the established standard for predicting oral bioavailability. The QED score from Bickerton et al. combines multiple desirability functions into a single drug-likeness metric.

Morgan fingerprints encode molecular topology into fixed-length vectors, enabling us to compute Tanimoto similarity between any two molecules. Bioisosteric replacements are systematic substitutions that maintain biological activity — this is the scientific basis for our mutation engine. And de novo drug design is the broader field of using AI to generate entirely novel molecules optimized for specific targets.

---

## Slide 14 — Extensibility & Future Scope
**Speaker B:**
Looking forward, the pipeline is designed for extensibility. Adding new diseases is straightforward — just provide a new CSV dataset. The Decision Tree could be replaced with more powerful models like Random Forest, XGBoost, or deep neural networks.

For generation, we could upgrade to Transformer architectures, Graph VAEs, or diffusion models — these are state-of-the-art in molecular generation. We plan to integrate external databases like ChEMBL and PubChem for much larger training sets.

Future additions include ADMET prediction for toxicity screening, 3D molecular conformer analysis for binding affinity estimation, and potentially clinical trial outcome prediction.

---

## Slide 15 — Thank You
**Speaker A:**
To summarize — we've built a complete AI-powered drug discovery pipeline that takes disease-specific data, scores known drugs, generates novel candidates, and ranks them using consistent ML models. It supports 5 diseases, extracts 12 molecular features, offers 2 generation modes, and the architecture is fully extensible.

**Speaker B:**
We'd like to thank our guide and the open-source community behind RDKit, scikit-learn, and PyTorch. We're now happy to take any questions.

**Both:**
Thank you.

---

## Timing Guide

| Slide | Speaker | Approx. Time |
|-------|---------|--------------|
| 1 | A | 0:30 |
| 2 | A | 1:30 |
| 3 | B | 1:15 |
| 4 | B | 1:00 |
| 5 | A | 1:30 |
| 6 | A | 1:15 |
| 7 | B | 1:00 |
| 8 | B | 1:15 |
| 9 | A | 1:15 |
| 10 | B | 1:30 |
| 11 | A | 1:15 |
| 12 | A | 1:00 |
| 13 | B | 1:15 |
| 14 | B | 1:00 |
| 15 | Both | 0:45 |
| **Total** | | **~17 min** |

## Speaker Split Summary

**Speaker A (Slides: 1, 2, 5, 6, 9, 11, 12, 15):**
- Introduction & problem
- System architecture & pipeline flow
- Disease datasets
- Round 1 & Round 2 scoring
- Filtering pipeline
- Closing summary

**Speaker B (Slides: 3, 4, 7, 8, 10, 13, 14, 15):**
- Objectives & tech stack
- Feature extraction & DrugScore
- Generative model
- Scientific foundation
- Future scope
- Closing
