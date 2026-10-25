"""
================================================================================
Computational Drug Discovery: ALK Bioactivity Prediction Web Application
Target Enzyme: Human Anaplastic Lymphoma Kinase (ALK, ChEMBL4247)
================================================================================
File Name   : app.py
Description : Interactive Streamlit Web Application for QSAR Bioactivity (pIC50)
              Prediction and Lipinski Rule-of-Five Profiling against ALK.
              Includes a live 5-step prediction workflow, a complete Part 1–5
              pipeline walkthrough tab, and an interactive EDA plots tab.
================================================================================
"""

import os
import shutil
import pickle
import subprocess
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# Optional RDKit integration for 2D chemical structure rendering & Lipinski descriptors
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, Draw
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

# ------------------------------------------------------------------------------
# STEP 1: Page Configuration & Header Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="ALK Bioactivity Predictor | Computational Drug Discovery",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .app-banner {
        background: linear-gradient(135deg, #0d254c 0%, #1a4480 100%);
        color: #ffffff;
        padding: 20px 26px;
        border-radius: 10px;
        margin-bottom: 18px;
        border-left: 6px solid #38bdf8;
        box-shadow: 0 2px 8px rgba(0,0,0,0.12);
    }
    .app-banner h2 {
        color: #ffffff !important;
        margin: 0 0 6px 0;
        font-size: 1.5rem;
    }
    .app-banner p {
        margin: 2px 0;
        font-size: 0.95rem;
        color: #e2e8f0;
    }
    .step-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 5px solid #2563eb;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 12px;
        color: #1e293b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# STEP 2: Core Helper Functions (Descriptor Calculation, Lipinski & QSAR Model)
# ------------------------------------------------------------------------------
def check_java_installed():
    """Verify whether the Java Runtime Environment (JRE/JDK) is accessible on the system PATH."""
    return shutil.which("java") is not None


def compute_pubchem_fingerprints(smiles_file_path="molecule.smi", output_csv="descriptors_output.csv"):
    """
    Executes PaDEL-Descriptor.jar via Java CLI to compute 881 binary PubChem
    substructure fingerprints (`PubchemFP0` through `PubchemFP880`).
    Automatically strips inorganic counter-ion salts (-removesalt) and
    standardizes nitro functional groups (-standardizenitro).
    """
    if os.path.exists(output_csv):
        os.remove(output_csv)

    padel_cmd = [
        "java",
        "-Xms1G",
        "-Xmx2G",
        "-Djava.awt.headless=true",
        "-jar",
        "./PaDEL-Descriptor/PaDEL-Descriptor.jar",
        "-removesalt",
        "-standardizenitro",
        "-fingerprints",
        "-descriptortypes",
        "./PaDEL-Descriptor/PubchemFingerprinter.xml",
        "-dir",
        "./",
        "-file",
        output_csv,
    ]
    proc = subprocess.run(padel_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if os.path.exists(smiles_file_path):
        os.remove(smiles_file_path)
    return proc.returncode == 0 and os.path.exists(output_csv), proc.stderr


def evaluate_lipinski_properties(df_molecules):
    """
    Calculates Lipinski's Rule-of-Five oral bioavailability descriptors using RDKit:
      1. Molecular Weight (MW <= 500 Da)
      2. Octanol-Water Partition Coefficient (LogP <= 5)
      3. Hydrogen Bond Donors (NumHDonors <= 5)
      4. Hydrogen Bond Acceptors (NumHAcceptors <= 10)
    """
    records = []
    for _, row in df_molecules.iterrows():
        smi = str(row["SMILES"]).strip()
        mol_id = str(row["Molecule_ID"]).strip()
        if RDKIT_AVAILABLE:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                mw = round(Descriptors.MolWt(mol), 2)
                logp = round(Descriptors.MolLogP(mol), 2)
                hbd = int(Lipinski.NumHDonors(mol))
                hba = int(Lipinski.NumHAcceptors(mol))
                tpsa = round(Descriptors.TPSA(mol), 2)
                violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
                ro5_pass = "Pass (Drug-Like)" if violations <= 1 else f"Fail ({violations} violations)"
                records.append({
                    "Molecule_ID": mol_id,
                    "MW (Da)": mw,
                    "LogP": logp,
                    "H-Bond Donors": hbd,
                    "H-Bond Acceptors": hba,
                    "TPSA (Å²)": tpsa,
                    "Lipinski Rule of 5": ro5_pass,
                })
                continue
        records.append({
            "Molecule_ID": mol_id,
            "MW (Da)": np.nan,
            "LogP": np.nan,
            "H-Bond Donors": np.nan,
            "H-Bond Acceptors": np.nan,
            "TPSA (Å²)": np.nan,
            "Lipinski Rule of 5": "N/A (RDKit not installed)",
        })
    return pd.DataFrame(records)


def load_or_retrain_alk_model(model_path="alk_model.pkl", dataset_path="alk_06_bioactivity_data_3class_pIC50_pubchem_fp.csv"):
    """
    Loads the pre-trained Random Forest Regressor (`alk_model.pkl`).
    If `alk_model.pkl` is missing or was pickled with an older version of scikit-learn,
    this function automatically invokes `train_alk_model.py` to build a fresh,
    compatible model in ~5 seconds.
    """
    if os.path.exists(model_path):
        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            desc_cols = list(pd.read_csv("descriptor_list.csv", nrows=1).columns)
            dummy_x = pd.DataFrame(np.zeros((1, len(desc_cols))), columns=desc_cols)
            _ = model.predict(dummy_x)
            return model
        except Exception:
            st.info("🔄 Refreshing `alk_model.pkl` to match your installed scikit-learn version...")

    from train_alk_model import train_and_export_alk_model
    return train_and_export_alk_model(csv_path=dataset_path, model_out=model_path)


def classify_predicted_potency(pic50_val):
    """
    Maps predicted pIC50 values to pharmacological bioactivity classes:
      - pIC50 >= 6.0 (IC50 <= 1,000 nM)     -> Active (High Inhibitory Potency)
      - 5.0 <= pIC50 < 6.0                  -> Intermediate
      - pIC50 < 5.0  (IC50 >= 10,000 nM)    -> Inactive (Low Inhibitory Potency)
    """
    if pic50_val >= 6.0:
        return "Active (pIC50 ≥ 6.0)"
    elif pic50_val >= 5.0:
        return "Intermediate (5.0–6.0)"
    return "Inactive (pIC50 < 5.0)"


def parse_uploaded_or_text_molecules(raw_text):
    """Parses space-, tab-, or comma-separated lines of `SMILES Molecule_ID`."""
    rows = []
    for idx, line in enumerate(raw_text.strip().splitlines()):
        clean_line = line.strip()
        if not clean_line or clean_line.lower().startswith("smiles"):
            continue
        parts = clean_line.replace(",", " ").replace("\t", " ").split()
        if len(parts) >= 2:
            rows.append({"SMILES": parts[0], "Molecule_ID": parts[1]})
        elif len(parts) == 1:
            rows.append({"SMILES": parts[0], "Molecule_ID": f"Compound_{idx+1}"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------
# STEP 3: Render Application Header Banner & Sidebar Controls
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="app-banner">
        <h2>🧬 ALK Bioactivity & Drug-Likeness Prediction Platform</h2>
        <p><b>Target Enzyme:</b> Human Anaplastic Lymphoma Kinase (<b>ALK</b>, <code>CHEMBL4247</code>) &bull; <b>Indication:</b> ALK-Positive Non-Small-Cell Lung Cancer (NSCLC)</p>
        <p>Quantitative Structure-Activity Relationship (QSAR) screening using 881-bit PubChem Substructure Fingerprints, Random Forest Regression, and Lipinski's Rule of Five.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if os.path.exists("logo.png"):
    with st.expander("🖼️ View Application Banner Image", expanded=False):
        st.image(Image.open("logo.png"), use_container_width=True)

with st.sidebar:
    st.header("🔬 Step 1: Select Input Data")
    st.markdown(
        "Provide candidate small molecules in **SMILES** notation along with their **ChEMBL / Compound ID**."
    )
    input_mode = st.radio(
        "Choose Input Method:",
        options=[
            "1. Built-in FDA-Approved ALK Inhibitors (Recommended Demo)",
            "2. Original Benchmark Example Compounds (.txt)",
            "3. Upload Custom SMILES File (.txt / .smi / .csv)",
            "4. Paste SMILES Strings Manually",
        ],
        index=0,
    )

    uploaded_file = None
    manual_text = ""

    if input_mode.startswith("3."):
        uploaded_file = st.file_uploader("Upload SMILES file (SMILES + Molecule_ID per line)", type=["txt", "smi", "csv"])
    elif input_mode.startswith("4."):
        default_paste = (
            "CC(C1=C(C=CC(=C1Cl)F)Cl)OC2=C(N=CC(=C2)C3=CN(N=C3)C4CCNCC4)N CHEMBL601719_Crizotinib\n"
            "CC1=CC(=C(C=C1C2CCNCC2)OC(C)C)NC3=NC=C(C(=N3)NC4=CC=CC=C4S(=O)(=O)C(C)C)Cl CHEMBL2403108_Ceritinib\n"
            "CCC1=C(C=C2C(=C1)C(=O)C3=C(C2(C)C)NC4=C3C=CC(=C4)C#N)N5CCC(CC5)N6CCOCC6 CHEMBL1738797_Alectinib"
        )
        manual_text = st.text_area("Enter one compound per line (`SMILES Molecule_ID`):", value=default_paste, height=150)

    run_prediction = st.button("🚀 Predict ALK Bioactivity (pIC50)", type="primary", use_container_width=True)

    st.markdown("---")
    st.subheader("📋 Model Specifications")
    st.caption("• **Target Enzyme:** Human ALK (`CHEMBL4247`)")
    st.caption("• **Disease Focus:** ALK+ Non-Small-Cell Lung Cancer (NSCLC)")
    st.caption("• **Curated Dataset:** 1,960 ChEMBL Compounds")
    st.caption("• **Fingerprints:** 881 PubChem bits → 228 High-Variance Features")
    st.caption("• **ML Algorithm:** Random Forest Regressor (500 Trees)")


# ------------------------------------------------------------------------------
# STEP 4: Main Application Tabs (Live Predictor + Full Part 1-5 Walkthrough)
# ------------------------------------------------------------------------------
tab_pred, tab_walkthrough, tab_eda = st.tabs([
    "🧪 Live Bioactivity Predictor",
    "📚 Complete Pipeline Walkthrough (Parts 1–5)",
    "📊 ALK Dataset & Model Evaluation Plots",
])

with tab_pred:
    st.markdown(
        """
        <div class="step-box">
        <b>How the Live Prediction Pipeline Works:</b><br>
        1️⃣ <b>Read Input SMILES:</b> Parses the chemical structure strings and ChEMBL IDs.<br>
        2️⃣ <b>Compute Molecular Descriptors (PaDEL-Descriptor):</b> Strips salts, standardizes nitro groups, and computes <b>881 binary PubChem Substructure Fingerprints</b>.<br>
        3️⃣ <b>Feature Selection (Variance Threshold):</b> Filters the 881 fingerprints down to the <b>228 high-variance structural features</b> learned during model training (<code>descriptor_list.csv</code>).<br>
        4️⃣ <b>Random Forest QSAR Prediction:</b> Feeds the 228 features into the trained <b>Random Forest Regressor (<code>alk_model.pkl</code>)</b> to predict <b>pIC50</b>, estimated <b>IC50 (nM)</b>, and <b>Lipinski Rule-of-Five</b> drug-likeness.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if run_prediction:
        # Resolve input dataframe based on sidebar selection
        input_df = pd.DataFrame()
        if input_mode.startswith("1."):
            with open("example_alk_inhibitors.txt", "r", encoding="utf-8") as f:
                input_df = parse_uploaded_or_text_molecules(f.read())
        elif input_mode.startswith("2."):
            with open("example_acetylcholinesterase.txt", "r", encoding="utf-8") as f:
                input_df = parse_uploaded_or_text_molecules(f.read())
        elif input_mode.startswith("3."):
            if uploaded_file is not None:
                input_df = parse_uploaded_or_text_molecules(uploaded_file.getvalue().decode("utf-8"))
            else:
                st.error("⚠️ Please upload a `.txt`, `.smi`, or `.csv` file in the sidebar first.")
        elif input_mode.startswith("4."):
            input_df = parse_uploaded_or_text_molecules(manual_text)

        if not input_df.empty:
            # --- Stage 1: Display Original Input Data ---
            st.subheader("Step 1: Original Input Query Compounds")
            st.write(f"Loaded **{len(input_df)}** candidate molecules for ALK bioactivity screening:")
            st.dataframe(input_df, use_container_width=True)

            # Verify Java is installed before running PaDEL-Descriptor
            if not check_java_installed():
                st.error(
                    "❌ **Java Runtime Not Found:** `PaDEL-Descriptor` requires Java to calculate molecular fingerprints. "
                    "Please follow the Java installation instructions in `README.md` and restart your terminal."
                )
            else:
                # Save molecule.smi in tab-separated format for PaDEL-Descriptor
                input_df[["SMILES", "Molecule_ID"]].to_csv("molecule.smi", sep="\t", header=False, index=False)

                # --- Stage 2: Calculate 881 PubChem Fingerprints ---
                with st.spinner("Step 2: Running PaDEL-Descriptor to calculate 881 PubChem Substructure Fingerprints..."):
                    calc_ok, err_msg = compute_pubchem_fingerprints("molecule.smi", "descriptors_output.csv")

                if not calc_ok:
                    st.error(f"PaDEL-Descriptor calculation failed: {err_msg}")
                else:
                    desc_full_df = pd.read_csv("descriptors_output.csv")
                    if "Name" in desc_full_df.columns:
                        desc_full_df = (
                            input_df[["Molecule_ID"]]
                            .merge(desc_full_df, left_on="Molecule_ID", right_on="Name", how="left")
                            .drop(columns=["Molecule_ID"])
                        )
                        desc_full_df.fillna(0, inplace=True)

                    st.subheader("Step 2: Calculated Molecular Descriptors (881 PubChem Fingerprints)")
                    st.caption(
                        f"PaDEL-Descriptor output dimensions: `{desc_full_df.shape[0]} rows × {desc_full_df.shape[1]} columns` "
                        "(`Name` + `PubchemFP0` … `PubchemFP880`)."
                    )
                    st.dataframe(desc_full_df, use_container_width=True)

                    # --- Stage 3: Subset to 228 High-Variance Features ---
                    st.subheader("Step 3: Subset of High-Variance Descriptors from Trained Model (228 Features)")
                    retained_feature_names = list(pd.read_csv("descriptor_list.csv", nrows=1).columns)
                    desc_subset_df = desc_full_df[retained_feature_names]
                    st.caption(
                        f"After applying `VarianceThreshold(threshold=0.10)`, **{desc_subset_df.shape[1]}** informative "
                        f"substructure fingerprints are retained out of 881 (`{desc_subset_df.shape[0]} rows × {desc_subset_df.shape[1]} columns`)."
                    )
                    st.dataframe(desc_subset_df, use_container_width=True)

                    # --- Stage 4: Apply Random Forest Model & Compute Predictions ---
                    st.subheader("Step 4: Prediction Output — ALK Inhibitory Potency (pIC50) & Drug-Likeness")
                    alk_model = load_or_retrain_alk_model()
                    predicted_pic50 = alk_model.predict(desc_subset_df)
                    predicted_ic50_nm = np.power(10.0, 9.0 - predicted_pic50)

                    lipinski_df = evaluate_lipinski_properties(input_df)

                    prediction_table = pd.DataFrame({
                        "Molecule_name": input_df["Molecule_ID"],
                        "pIC50": np.round(predicted_pic50, 4),
                        "Estimated_IC50 (nM)": np.round(predicted_ic50_nm, 2),
                        "Predicted_Bioactivity_Class": [classify_predicted_potency(v) for v in predicted_pic50],
                    })
                    final_output_df = pd.concat([prediction_table, lipinski_df.drop(columns=["Molecule_ID"])], axis=1)

                    # Summary KPI Metrics
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total Compounds Screened", len(final_output_df))
                    m2.metric("Most Potent Candidate (Max pIC50)", f"{final_output_df['pIC50'].max():.4f}")
                    m3.metric("Active Compounds (pIC50 ≥ 6.0)", int((final_output_df["pIC50"] >= 6.0).sum()))

                    st.dataframe(final_output_df, use_container_width=True)

                    # CSV Download Button
                    csv_bytes = final_output_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📥 Download Predictions as CSV (alk_predictions.csv)",
                        data=csv_bytes,
                        file_name="alk_predictions.csv",
                        mime="text/csv",
                    )

                    # --- Stage 5: 2D Chemical Structure Visualization (RDKit) ---
                    if RDKIT_AVAILABLE:
                        st.subheader("Step 5: 2D Molecular Structure Gallery & Predicted Potency")
                        mol_objs, mol_legends = [], []
                        for idx, r in input_df.iterrows():
                            m = Chem.MolFromSmiles(r["SMILES"])
                            if m is not None:
                                mol_objs.append(m)
                                mol_legends.append(f"{r['Molecule_ID']} | pIC50 = {predicted_pic50[idx]:.2f}")
                        if mol_objs:
                            mol_grid_img = Draw.MolsToGridImage(
                                mol_objs, molsPerRow=3, subImgSize=(300, 230), legends=mol_legends
                            )
                            st.image(mol_grid_img)
    else:
        st.info(
            "👈 **Ready to Start:** In the left sidebar, keep option **1. Built-in FDA-Approved ALK Inhibitors** selected "
            "(or upload your own `.txt` file) and click **🚀 Predict ALK Bioactivity (pIC50)** to see all steps execute live!"
        )

with tab_walkthrough:
    st.subheader("📚 End-to-End Methodology Walkthrough (Parts 1 to 5)")
    st.markdown(
        """
        This tab summarizes every stage of the pipeline alongside the 5 Jupyter notebooks in the `notebooks/` folder:

        ---
        #### **Part 1: ChEMBL Data Collection & Preprocessing (`ALK_Drug_Discovery_Part_1_Data_Collection.ipynb`)**
        * **Target Enzyme:** Human **Anaplastic Lymphoma Kinase (`ALK`, `CHEMBL4247`)** — a receptor tyrosine kinase whose chromosomal rearrangements (such as *EML4-ALK*) drive ~5% of non-small-cell lung cancer (NSCLC) cases.
        * **Bioactivity Filtering:** Queried ChEMBL for `standard_type = "IC50"` in nanomolar ($\text{nM}$), dropped missing records, and deduplicated by `canonical_smiles` to obtain **1,960 unique compounds**.
        * **Class Labeling:** Labeled compounds as **Active** ($\text{IC}_{50} \le 1,000\text{ nM}$, $1,476$ compounds), **Intermediate** ($1,000\text{ nM} < \text{IC}_{50} < 10,000\text{ nM}$, $265$ compounds), or **Inactive** ($\text{IC}_{50} \ge 10,000\text{ nM}$, $219$ compounds).

        ---
        #### **Part 2: Exploratory Data Analysis & Lipinski's Rule of Five (`ALK_Drug_Discovery_Part_2_Exploratory_Data_Analysis.ipynb`)**
        * **Salt Stripping:** Cleaned SMILES strings by splitting on `.` and retaining the largest organic parent fragment.
        * **Lipinski Rule-of-Five Calculation:** Computed `MW` ($\le 500\text{ Da}$), `LogP` ($\le 5$), `NumHDonors` ($\le 5$), and `NumHAcceptors` ($\le 10$) via RDKit.
        * **$\text{pIC}_{50}$ Transformation:** Capped maximum $\text{IC}_{50}$ at $10^8\text{ nM}$ and transformed nanomolar $\text{IC}_{50}$ to molar negative logarithm:
          $$\text{pIC}_{50} = -\log_{10}\left(\text{IC}_{50}\,[\text{nM}] \times 10^{-9}\right)$$
        * **Mann-Whitney U Statistical Testing:** Verified statistically significant differences ($p < 0.05$) between `active` and `inactive` classes across `pIC50`, `MW`, `NumHDonors`, and `NumHAcceptors`.

        ---
        #### **Part 3: Molecular Fingerprint Calculation (`ALK_Drug_Discovery_Part_3_Descriptor_Calculation.ipynb`)**
        * Exported `[canonical_smiles, molecule_chembl_id]` to `molecule.smi`.
        * Executed `PaDEL-Descriptor.jar` with `-removesalt`, `-standardizenitro`, and `PubchemFingerprinter.xml` to compute **881 binary substructure fingerprints** (`PubchemFP0`–`PubchemFP880`), combined with `pIC50` into `alk_06_bioactivity_data_3class_pIC50_pubchem_fp.csv` (`1,960 rows × 882 columns`).

        ---
        #### **Part 4: Random Forest QSAR Model & Hyperparameter Tuning (`ALK_Drug_Discovery_Part_4_Random_Forest_and_Tuning.ipynb`)**
        * **Low-Variance Filtering:** Applied `VarianceThreshold(threshold=0.10)`, reducing the `881` binary fingerprints to **228 high-variance descriptors** (`descriptor_list.csv`).
        * **80/20 Train-Test Split:** Trained on `1,568` compounds and evaluated on `392` test compounds ($R^2 = 0.64$, $\text{RMSE} = 0.84$).
        * **Hyperparameter Tuning:** Used `GridSearchCV` across `max_features` ($1\dots10$) and `n_estimators` ($10\dots300$) and plotted **2D Contour** and **3D Surface** response landscapes.
        * **Model Serialization:** Exported the production 500-tree Random Forest model to `alk_model.pkl`.

        ---
        #### **Part 5: Multi-Model Comparison (`ALK_Drug_Discovery_Part_5_Compare_Regressors.ipynb`)**
        * Benchmarked **35+ regression algorithms** using `LazyRegressor`. Top performers on the ALK dataset include `LGBMRegressor` ($R^2 = 0.65$), `HistGradientBoostingRegressor` ($R^2 = 0.65$), `RandomForestRegressor` ($R^2 = 0.64$), and `MLPRegressor` ($R^2 = 0.63$).
        """
    )

with tab_eda:
    st.subheader("📊 Curated ALK Training Dataset & Model Evaluation")
    if os.path.exists("alk_06_bioactivity_data_3class_pIC50_pubchem_fp.csv"):
        alk_train_df = pd.read_csv("alk_06_bioactivity_data_3class_pIC50_pubchem_fp.csv")
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**1. Distribution of Experimental $\text{pIC}_{50}$ Across 1,960 ALK Compounds**")
            fig1, ax1 = plt.subplots(figsize=(5.5, 4.2))
            sns.histplot(alk_train_df["pIC50"], bins=30, kde=True, color="#1d4ed8", ax=ax1)
            ax1.axvline(6.0, color="#15803d", linestyle="--", linewidth=2, label="Active Cutoff (pIC50 ≥ 6.0)")
            ax1.axvline(5.0, color="#b91c1c", linestyle="--", linewidth=2, label="Inactive Cutoff (pIC50 ≤ 5.0)")
            ax1.set_xlabel("Experimental pIC50", fontweight="bold")
            ax1.set_ylabel("Number of Compounds", fontweight="bold")
            ax1.legend()
            st.pyplot(fig1)

        with col_right:
            st.markdown("**2. Box Plot of Active vs. Inactive ALK Compounds**")
            active_inactive_df = alk_train_df[(alk_train_df["pIC50"] >= 6.0) | (alk_train_df["pIC50"] <= 5.0)].copy()
            active_inactive_df["Bioactivity Class"] = np.where(
                active_inactive_df["pIC50"] >= 6.0, "active", "inactive"
            )
            fig2, ax2 = plt.subplots(figsize=(5.5, 4.2))
            sns.boxplot(
                x="Bioactivity Class",
                y="pIC50",
                hue="Bioactivity Class",
                data=active_inactive_df,
                palette=["#3b82f6", "#e07a5f"],
                legend=False,
                ax=ax2,
            )
            ax2.set_xlabel("Bioactivity Class", fontweight="bold")
            ax2.set_ylabel("pIC50 Value", fontweight="bold")
            st.pyplot(fig2)

        st.markdown("**3. Summary Statistics of Curated ALK Dataset (`1,960` Compounds)**")
        st.dataframe(alk_train_df["pIC50"].describe().to_frame().T, use_container_width=True)
