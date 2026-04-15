"""
Drug Design Pipeline — Streamlit Web UI
=========================================
Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys, os

sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader        import load_disease_with_features, SUPPORTED_DISEASES
from src.feature_extraction import extract_features_batch, feature_columns
from src.decision_tree_model import DrugDecisionTree
from src.generative_model   import generate_analogs

# ──────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Drug Design AI",
    page_icon="💊",
    layout="wide",
)

st.title("💊 AI-Powered Drug Design Pipeline")
st.markdown("""
> **How it works:**
> 1. Select a disease → load known drug molecules
> 2. Extract molecular features (MW, LogP, QED, etc.)
> 3. **Decision Tree (Round 1)** ranks known molecules
> 4. **Generative AI** creates novel analog molecules
> 5. **Decision Tree (Round 2)** ranks generated molecules
""")

# ──────────────────────────────────────────────────
# Sidebar controls
# ──────────────────────────────────────────────────
st.sidebar.header("⚙️ Pipeline Settings")

disease = st.sidebar.selectbox(
    "Target Disease",
    options=list(SUPPORTED_DISEASES.keys()),
    format_func=lambda x: x.capitalize()
)

top_k1  = st.sidebar.slider("Top-K (Round 1)", 1, 10, 5)
n_gen   = st.sidebar.slider("Molecules to Generate", 5, 100, 30)
top_k2  = st.sidebar.slider("Top-K (Round 2)", 1, 10, 5)
seed    = st.sidebar.number_input("Random Seed", value=42, step=1)
sim_min = st.sidebar.slider("Min Tanimoto Similarity", 0.1, 0.6, 0.3)
sim_max = st.sidebar.slider("Max Tanimoto Similarity", 0.5, 1.0, 0.85)

run_btn = st.sidebar.button("🚀 Run Pipeline", type="primary", use_container_width=True)

# ──────────────────────────────────────────────────
# Session state
# ──────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results = None


def run_pipeline(disease, top_k1, n_gen, top_k2, seed, sim_min, sim_max):
    results = {}

    # ── Round 1 ──
    with st.spinner("Loading dataset and extracting features..."):
        df = load_disease_with_features(disease)
        results["dataset_df"] = df

    with st.spinner("Training Decision Tree (Round 1)..."):
        dt = DrugDecisionTree(max_depth=5, random_state=int(seed))
        metrics = dt.fit(df, verbose=False)
        results["metrics"] = metrics
        results["dt"] = dt

    with st.spinner("Ranking molecules (Round 1)..."):
        top1 = dt.rank_molecules(df, top_n=top_k1)
        results["round1_top"] = top1

    # ── Generation ──
    best_smiles    = top1.iloc[0]["SMILES"]
    partner_smiles = top1["SMILES"].tolist()[1:]

    with st.spinner("Generating novel molecules..."):
        gen_smiles = generate_analogs(
            seed_smiles    = best_smiles,
            n_molecules    = n_gen,
            sim_min        = sim_min,
            sim_max        = sim_max,
            partner_smiles = partner_smiles,
            random_seed    = int(seed),
        )
        results["generated_smiles"] = gen_smiles

    # ── Round 2 ──
    if gen_smiles:
        with st.spinner("Extracting features for generated molecules..."):
            gen_df = extract_features_batch(gen_smiles)
            results["generated_df"] = gen_df

        with st.spinner("Ranking generated molecules (Round 2)..."):
            top2 = dt.rank_molecules(gen_df, top_n=top_k2)
            results["round2_top"] = top2
    else:
        results["generated_df"] = pd.DataFrame()
        results["round2_top"]   = pd.DataFrame()

    return results


# ──────────────────────────────────────────────────
# Main content
# ──────────────────────────────────────────────────
if run_btn:
    st.session_state.results = run_pipeline(
        disease, top_k1, n_gen, top_k2, seed, sim_min, sim_max
    )

results = st.session_state.results

if results is None:
    st.info("👈 Configure settings in the sidebar and click **Run Pipeline** to start.")
    st.stop()

# ── Tabs ──
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dataset Overview",
    "🌳 Round 1 — Best Known",
    "🧬 Generated Molecules",
    "🏆 Round 2 — Best Generated",
    "📈 Feature Analysis",
])

# ── Tab 1: Dataset ──
with tab1:
    df = results["dataset_df"]
    st.subheader(f"Disease Dataset: {disease.capitalize()}")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Molecules", len(df))
    col2.metric("Lipinski Compliant", int(df["Lipinski"].sum()))
    col3.metric("Avg QED", f"{df['QED'].mean():.3f}")
    col4.metric("Avg DrugScore", f"{df['DrugScore'].mean():.1f}")

    st.dataframe(
        df[["name", "SMILES", "MW", "LogP", "HBD", "HBA",
            "TPSA", "QED", "Lipinski", "DrugScore"]
           if "name" in df.columns else
           ["SMILES", "MW", "LogP", "HBD", "HBA", "TPSA", "QED", "Lipinski", "DrugScore"]
        ].sort_values("DrugScore", ascending=False),
        use_container_width=True, height=400
    )

    # DT metrics
    m = results.get("metrics", {})
    if m:
        st.subheader("Decision Tree Training Metrics")
        cols = st.columns(len(m))
        for col, (k, v) in zip(cols, m.items()):
            col.metric(k.replace("_", " ").title(), str(v))

# ── Tab 2: Round 1 ──
with tab2:
    top1 = results["round1_top"]
    st.subheader(f"Top {len(top1)} Known Drug Candidates (Round 1)")

    for i, row in top1.iterrows():
        name = row.get("name", f"Molecule {i+1}")
        with st.expander(f"🥇 Rank {row['Rank']}: {name}  |  Score: {row['PredictedScore']:.2f}"):
            c1, c2 = st.columns([2, 1])
            with c1:
                st.code(row["SMILES"], language="text")
            with c2:
                st.metric("MW",       f"{row['MW']} Da")
                st.metric("LogP",     row["LogP"])
                st.metric("QED",      f"{row['QED']:.3f}")
                st.metric("Lipinski", "✅ Pass" if row["Lipinski"] else "❌ Fail")
                st.metric("DrugScore", f"{row['DrugScore']}")

    # Feature importance
    dt = results["dt"]
    imp = dt.feature_importance_plot()
    imp_df = pd.DataFrame(list(imp.items()), columns=["Feature", "Importance"])
    imp_df = imp_df.sort_values("Importance", ascending=False)

    st.subheader("Feature Importances")
    fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                 color="Importance", color_continuous_scale="Blues",
                 title="Decision Tree Feature Importances")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

# ── Tab 3: Generated Molecules ──
with tab3:
    gen_df = results.get("generated_df", pd.DataFrame())
    gen_smiles = results.get("generated_smiles", [])

    st.subheader("Generated Novel Molecules")
    col1, col2 = st.columns(2)
    col1.metric("Total Generated", len(gen_smiles))
    col2.metric("Valid (RDKit)", len(gen_df))

    if not gen_df.empty:
        st.dataframe(
            gen_df[["SMILES", "MW", "LogP", "HBD", "HBA",
                    "TPSA", "QED", "Lipinski", "DrugScore"]]
            .sort_values("DrugScore", ascending=False),
            use_container_width=True, height=400
        )

        # Scatter: LogP vs QED coloured by DrugScore
        fig = px.scatter(
            gen_df, x="LogP", y="QED", color="DrugScore",
            color_continuous_scale="RdYlGn",
            hover_data=["SMILES", "MW", "TPSA"],
            title="Generated Molecules: LogP vs QED",
        )
        fig.add_vline(x=5,   line_dash="dash", line_color="red",  annotation_text="LogP=5")
        fig.add_hline(y=0.5, line_dash="dash", line_color="blue", annotation_text="QED=0.5")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No valid molecules were generated. Try adjusting similarity thresholds.")

# ── Tab 4: Round 2 ──
with tab4:
    top2 = results.get("round2_top", pd.DataFrame())
    st.subheader(f"Top {len(top2)} Generated Drug Candidates (Round 2)")

    if not top2.empty:
        for i, row in top2.iterrows():
            with st.expander(f"🏆 Rank {row['Rank']}  |  Score: {row['PredictedScore']:.2f}"):
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.code(row["SMILES"], language="text")
                with c2:
                    st.metric("MW",       f"{row['MW']} Da")
                    st.metric("LogP",     row["LogP"])
                    st.metric("QED",      f"{row['QED']:.3f}")
                    st.metric("Lipinski", "✅ Pass" if row["Lipinski"] else "❌ Fail")
                    st.metric("DrugScore", f"{row['DrugScore']}")

        # Compare Round1 vs Round2 best
        st.subheader("Comparison: Best Known vs Best Generated")
        best1 = results["round1_top"].iloc[0]
        best2 = top2.iloc[0]

        compare_df = pd.DataFrame({
            "Metric": ["MW (Da)", "LogP", "HBD", "HBA", "TPSA", "QED", "DrugScore"],
            "Best Known"     : [best1["MW"], best1["LogP"], best1["HBD"],
                                best1["HBA"], best1["TPSA"], best1["QED"], best1["DrugScore"]],
            "Best Generated" : [best2["MW"], best2["LogP"], best2["HBD"],
                                best2["HBA"], best2["TPSA"], best2["QED"], best2["DrugScore"]],
        })

        fig = go.Figure(data=[
            go.Bar(name="Best Known",     x=compare_df["Metric"], y=compare_df["Best Known"]),
            go.Bar(name="Best Generated", x=compare_df["Metric"], y=compare_df["Best Generated"]),
        ])
        fig.update_layout(barmode="group", title="Best Known vs Best Generated Molecule")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(compare_df, use_container_width=True)
    else:
        st.warning("No valid generated molecules passed the decision tree filter.")

# ── Tab 5: Feature Analysis ──
with tab5:
    df      = results["dataset_df"]
    gen_df  = results.get("generated_df", pd.DataFrame())

    st.subheader("Feature Distribution: Known vs Generated")

    if not gen_df.empty:
        df["source"]     = "Known"
        gen_df["source"] = "Generated"
        combined = pd.concat([df, gen_df], ignore_index=True)

        feat = st.selectbox("Select Feature", feature_columns())
        fig  = px.histogram(
            combined, x=feat, color="source", barmode="overlay",
            nbins=20, opacity=0.7,
            title=f"Distribution of {feat}: Known vs Generated",
            color_discrete_map={"Known": "steelblue", "Generated": "coral"}
        )
        st.plotly_chart(fig, use_container_width=True)

        # Lipinski compliance comparison
        st.subheader("Lipinski Compliance Comparison")
        lip_data = pd.DataFrame({
            "Source"   : ["Known", "Generated"],
            "Compliant": [int(df["Lipinski"].sum()), int(gen_df["Lipinski"].sum())],
            "Total"    : [len(df), len(gen_df)],
        })
        lip_data["% Compliant"] = (lip_data["Compliant"] / lip_data["Total"] * 100).round(1)
        st.dataframe(lip_data, use_container_width=True)

        fig2 = px.bar(lip_data, x="Source", y="% Compliant",
                      color="Source", text="% Compliant",
                      title="Lipinski Rule-of-5 Compliance (%)",
                      color_discrete_map={"Known": "steelblue", "Generated": "coral"})
        fig2.update_traces(texttemplate="%{text}%", textposition="outside")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Run the pipeline with generation to see comparisons.")
