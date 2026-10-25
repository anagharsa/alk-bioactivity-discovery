# 🧬 Computational Drug Discovery: ALK Bioactivity Prediction (QSAR & Streamlit Web App)

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest%20QSAR-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit%20%26%20PaDEL-10b981)](https://www.rdkit.org/)
[![Streamlit](https://img.shields.io/badge/Web%20App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Target](https://img.shields.io/badge/ChEMBL%20Target-ALK%20(CHEMBL4247)-6366f1)](https://www.ebi.ac.uk/chembl/explore/target/CHEMBL4247)

An end-to-end **Bioinformatics & Quantitative Structure-Activity Relationship (QSAR)** machine learning pipeline and interactive **Streamlit web application** for discovering and screening potent small-molecule inhibitors targeting **Anaplastic Lymphoma Kinase (`ALK`, *Homo sapiens* — `CHEMBL4247`)**.

---

## 🎯 Problem Statement & What This Project Solves

### **The Clinical & Drug Discovery Challenge**
1. **ALK-Positive Lung Cancer:** **Anaplastic Lymphoma Kinase (ALK)** is a receptor tyrosine kinase encoded by the *ALK* gene. Oncogenic chromosomal rearrangements (such as the *EML4-ALK* fusion), point mutations, and amplifications drive **ALK-positive non-small-cell lung cancer (NSCLC)** (~5% of all lung cancer patients, often metastatic), anaplastic large-cell lymphoma, and neuroblastoma.
2. **High Cost & Attrition of Wet-Lab Screening:** Traditional *in vitro* High-Throughput Screening (HTS) and experimental synthesis cost millions of dollars and take years to evaluate candidate compounds, with high late-stage clinical trial failure rates due to poor potency or unfavorable pharmacokinetic (ADME) profiles.

### **What This Project Solves & How It Solves It**
This project replaces manual trial-and-error screening with an **in silico QSAR Machine Learning Pipeline** and **Real-Time Web Screening Tool** that predicts a molecule's biological inhibitory potency (**pIC50**) directly from its 1D chemical structure (`SMILES` notation) before chemical synthesis:

| Stage | How It Works | Output / Value Added |
| :--- | :--- | :--- |
| **1. Bioactivity Data Curation (`Part 1`)** | Queries the EMBL-EBI **ChEMBL Database** via `chembl_webresource_client` for human **ALK (`CHEMBL4247`)**, filters for standard **IC50** assays in **nM**, drops incomplete records, and deduplicates chemical structures. | **1,960 unique ALK compounds** stratified into **Active** (<= 1,000 nM, 1,476), **Intermediate** (265), and **Inactive** (>= 10,000 nM, 219). |
| **2. Lipinski Oral Drug-Likeness & EDA (`Part 2`)** | Strips counter-ion salts from SMILES strings, calculates **Lipinski's Rule-of-Five** descriptors (`MW`, `LogP`, `NumHDonors`, `NumHAcceptors`) using **RDKit**, transforms IC50 into logarithmic **pIC50 = -log10(IC50 [M])**, and runs non-parametric **Mann-Whitney U tests**. | Statistically validates (p < 0.05) structural differences between active and inactive inhibitors across chemical space. |
| **3. Substructure Fingerprinting (`Part 3`)** | Executes **PaDEL-Descriptor** (`PubchemFingerprinter.xml`) with automated salt stripping (`-removesalt`) and nitro standardization (`-standardizenitro`). | Encodes each molecule into **881 binary PubChem Substructure Fingerprints** (`PubchemFP0`–`PubchemFP880`). |
| **4. QSAR Model Building & Tuning (`Part 4`)** | Applies `VarianceThreshold(0.10)` to eliminate low-variance bits (881 -> **228 high-variance features**), trains a **Random Forest Regressor** on an 80/20 split, tunes `max_features` x `n_estimators` via 5-fold `GridSearchCV`, and exports `alk_model.pkl`. | Achieves **R² = 0.64** (RMSE = 0.84) on held-out test compounds and **R² = 0.93** (MSE = 0.13) on the full curated training set. |
| **5. Multi-Model Benchmarking (`Part 5`)** | Benchmarks **35+ regression algorithms** (`LGBMRegressor`, `HistGradientBoostingRegressor`, `RandomForestRegressor`, `MLPRegressor`, `NuSVR`, `SVR`, `XGBRegressor`, etc.). | Confirms tree-ensemble and gradient-boosting models achieve the highest predictive accuracy on ALK fingerprints. |
| **6. Interactive Web App (`app.py`)** | Deploys the trained QSAR model and live PaDEL/RDKit calculators inside a multi-tab **Streamlit** interface. | Screens custom SMILES or built-in FDA-approved ALK drugs (`Crizotinib`, `Ceritinib`, `Alectinib`, `Brigatinib`, `Lorlatinib`) in seconds with CSV export and 2D structure drawings. |

---

## 🖼️ Visual Results & Screenshots

### **1. Exploratory Data Analysis & Lipinski Rule-of-Five Profiling (`Part 2`)**
Active (`pIC50 >= 6.0`) and inactive (`pIC50 <= 5.0`) ALK inhibitors occupy distinct regions in molecular weight vs. lipophilicity (`MW` vs. `LogP`) chemical space and exhibit statistically significant differences (`p < 0.05`, Mann-Whitney U test) across hydrogen-bond donors and acceptors:

![Lipinski Descriptors and pIC50 Boxplots](assets/plot_eda_boxplots.png)

![Chemical Space MW vs LogP Scatter Plot](assets/plot_MW_vs_LogP.png)

### **2. Random Forest QSAR Regression & Hyperparameter Tuning (`Part 4`)**
Evaluating the Random Forest model on the 20% held-out test set yields strong correlation between experimental and predicted `pIC50` values, while hyperparameter tuning maps test `R²` across `n_estimators`:

![Experimental vs Predicted pIC50 Scatter Plot](assets/plot_experimental_vs_predicted.png)

![Hyperparameter Tuning Plot](assets/plot_hyperparameter_tuning.png)

### **3. Benchmarking Machine Learning Regressors (`Part 5`)**
Comparing machine learning regressors on the identical PubChem fingerprint split highlights tree-ensemble, gradient-boosting, and neural models as the top-performing architectures:

![Model Comparison R-Squared and RMSE Bar Charts](assets/plot_model_comparison.png)

### **4. Interactive Streamlit Web Application (`app.py`)**
The Streamlit web application takes SMILES strings and compound IDs, computes the 881 PubChem fingerprints via `PaDEL-Descriptor`, filters down to the 228 model features, predicts `pIC50` and nanomolar `IC50 (nM)`, evaluates Lipinski's Rule of Five, and renders 2D molecular structures:

![Streamlit Web Application Prediction Output](assets/streamlit_webapp_preview.png)

---

## 📓 Executed Jupyter Notebooks (Viewable Directly on GitHub)

All **5 Jupyter Notebooks** in the `./notebooks/` directory have been **pre-executed and saved with their full outputs, tables, and embedded PNG plots**. Anyone visiting this GitHub repository can click any notebook below to read the code, explanations, and visual outputs directly in their browser—or open them in Google Colab / local Jupyter to re-run them from scratch:

1. [`notebooks/ALK_Drug_Discovery_Part_1_Data_Collection.ipynb`](./notebooks/ALK_Drug_Discovery_Part_1_Data_Collection.ipynb) — ChEMBL API target query (`CHEMBL4247`), IC50 filtering, deduplication (`1,960` compounds), and bioactivity class labeling.
2. [`notebooks/ALK_Drug_Discovery_Part_2_Exploratory_Data_Analysis.ipynb`](./notebooks/ALK_Drug_Discovery_Part_2_Exploratory_Data_Analysis.ipynb) — SMILES salt stripping, RDKit Lipinski Rule-of-5 calculation, `IC50 -> pIC50` transformation, Box/Scatter plots, and Mann-Whitney U tests.
3. [`notebooks/ALK_Drug_Discovery_Part_3_Descriptor_Calculation.ipynb`](./notebooks/ALK_Drug_Discovery_Part_3_Descriptor_Calculation.ipynb) — `.smi` preparation and headless `PaDEL-Descriptor` calculation of 881 PubChem Substructure Fingerprints (`alk_06_bioactivity_data_3class_pIC50_pubchem_fp.csv`).
4. [`notebooks/ALK_Drug_Discovery_Part_4_Random_Forest_and_Tuning.ipynb`](./notebooks/ALK_Drug_Discovery_Part_4_Random_Forest_and_Tuning.ipynb) — `VarianceThreshold(0.10)` feature selection (`228` features), 80/20 Random Forest evaluation, hyperparameter tuning plots, and `alk_model.pkl` export.
5. [`notebooks/ALK_Drug_Discovery_Part_5_Compare_Regressors.ipynb`](./notebooks/ALK_Drug_Discovery_Part_5_Compare_Regressors.ipynb) — Automated benchmarking of machine learning regression models with `R²` and `RMSE` bar charts.

---

## 📂 Repository Structure

```text
alk-bioactivity-discovery/
├── app.py                                      # Interactive Streamlit Web Application (Part 6)
├── train_alk_model.py                          # Standalone Script to Train/Rebuild alk_model.pkl & Verify Metrics
├── bioactivity_prediction_app.ipynb            # Root Notebook for Model Building & Pickle Export
├── alk_06_bioactivity_data_3class_pIC50_pubchem_fp.csv  # Final Curated ALK Dataset (1,960 compounds × 881 PubChemFP + pIC50)
├── descriptor_list.csv                         # 228 High-Variance PubChemFP Features Retained by VarianceThreshold(0.10)
├── descriptors_output.csv                      # Sample PaDEL-Descriptor Output Matrix
├── example_alk_inhibitors.txt                  # Built-in Demo SMILES: FDA-Approved ALK Drugs (Crizotinib, Ceritinib, Alectinib, Brigatinib, Lorlatinib)
├── example_acetylcholinesterase.txt            # Original Benchmark Example SMILES File
├── logo.png                                    # Application Header Banner Image
├── requirements.txt                            # Python Dependencies for Local Execution & Streamlit Cloud
├── run_project.sh                              # One-Click macOS / Linux Setup & App Launcher
├── run_project.bat                             # One-Click Windows Setup & App Launcher
├── README.md                                   # Project Documentation, Visual Results & Setup Guide
├── .gitignore                                  # Excludes alk_model.pkl (>90MB) and venv/ from Git commits
├── PaDEL-Descriptor/                           # Bundled PaDEL-Descriptor Java CLI & PubchemFingerprinter.xml
├── assets/                                     # Generated EDA, Regression, Tuning, Benchmark & Web App Screenshots
├── data/                                       # Complete Sequence of Curated ALK Datasets (alk_01 to alk_06)
└── notebooks/                                  # Pre-Executed 5-Part Jupyter Notebooks (with Inline Outputs & Plots)
    ├── ALK_Drug_Discovery_Part_1_Data_Collection.ipynb
    ├── ALK_Drug_Discovery_Part_2_Exploratory_Data_Analysis.ipynb
    ├── ALK_Drug_Discovery_Part_3_Descriptor_Calculation.ipynb
    ├── ALK_Drug_Discovery_Part_4_Random_Forest_and_Tuning.ipynb
    └── ALK_Drug_Discovery_Part_5_Compare_Regressors.ipynb
```

---

## 🚀 Quickstart: How Anyone Can Clone & Run This Project

### **1. Prerequisites**
- **Python 3.9 – 3.12** ([python.org/downloads](https://www.python.org/downloads/))
- **Java Runtime / OpenJDK 11+** ([adoptium.net](https://adoptium.net/)) — required by `PaDEL-Descriptor.jar` to compute molecular fingerprints. Verify with `java -version`.

### **2. Clone the Repository & Launch (One Command)**
```bash
git clone https://github.com/<YOUR-GITHUB-USERNAME>/alk-bioactivity-discovery.git
cd alk-bioactivity-discovery

# On macOS / Linux:
chmod +x run_project.sh && ./run_project.sh

# On Windows:
run_project.bat
```

### **3. Or Run Step-by-Step Manually**
```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Train/verify the Random Forest QSAR model (generates alk_model.pkl in ~5s)
python train_alk_model.py

# 4. Launch the interactive Streamlit web application
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser to screen the built-in FDA-approved ALK inhibitors (`Crizotinib`, `Ceritinib`, `Alectinib`, `Brigatinib`, `Lorlatinib`), upload a custom `.txt`/`.smi` file, or paste SMILES strings directly.
