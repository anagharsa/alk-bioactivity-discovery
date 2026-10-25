"""
================================================================================
Computational Drug Discovery: ALK QSAR Model Training & Validation Pipeline
Target Enzyme: Human Anaplastic Lymphoma Kinase (ALK, ChEMBL4247)
================================================================================
Script Name : train_alk_model.py
Description : Standalone training and validation pipeline for the ALK Bioactivity
              Random Forest Regressor:
              1. Reads `alk_06_bioactivity_data_3class_pIC50_pubchem_fp.csv`
                 (1,960 compounds x 881 PubChem fingerprints + pIC50 target).
              2. Applies VarianceThreshold(0.10) to remove low-variance binary
                 fingerprints, retaining 228 informative substructure features
                 and saving their names to `descriptor_list.csv`.
              3. Evaluates an 80/20 train-test split and prints R^2, RMSE, MAE,
                 and sample Actual vs. Predicted pIC50 values.
              4. Trains the final production RandomForestRegressor (500 trees)
                 and exports `alk_model.pkl` compatible with your local Python
                 and scikit-learn version.
================================================================================
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def train_and_export_alk_model(
    csv_path="alk_06_bioactivity_data_3class_pIC50_pubchem_fp.csv",
    descriptor_out="descriptor_list.csv",
    model_out="alk_model.pkl",
    variance_cutoff=0.10,
    n_trees=500,
    seed=42,
):
    print("=" * 78)
    print(" COMPUTATIONAL DRUG DISCOVERY — ALK QSAR MODEL TRAINING PIPELINE")
    print("=" * 78)

    # --------------------------------------------------------------------------
    # STEP 1: Load the Curated ALK PubChem Fingerprint Dataset
    # --------------------------------------------------------------------------
    print(f"\n[Step 1/4] Loading ALK fingerprint dataset: '{csv_path}'...")
    alk_df = pd.read_csv(csv_path)
    X_all = alk_df.drop(columns=["pIC50"])
    y_target = alk_df["pIC50"]
    print(f"           -> Total Compounds : {alk_df.shape[0]}")
    print(f"           -> Raw Fingerprints: {X_all.shape[1]} (PubchemFP0 .. PubchemFP880)")
    print(f"           -> pIC50 Range     : {y_target.min():.2f} to {y_target.max():.2f} (Mean: {y_target.mean():.2f})")

    # --------------------------------------------------------------------------
    # STEP 2: Remove Low-Variance Fingerprint Features (VarianceThreshold = 0.10)
    # --------------------------------------------------------------------------
    print(f"\n[Step 2/4] Applying VarianceThreshold(threshold={variance_cutoff}) feature selection...")
    selector = VarianceThreshold(threshold=variance_cutoff)
    selector.fit(X_all)
    retained_cols = X_all.columns[selector.get_support(indices=True)]
    X_filtered = X_all[retained_cols]

    # Save the 228 selected feature column headers so the Streamlit app uses the exact same subset
    X_filtered.to_csv(descriptor_out, index=False)
    print(f"           -> Retained {X_filtered.shape[1]} high-variance descriptors out of {X_all.shape[1]}")
    print(f"           -> Saved feature schema to '{descriptor_out}'")

    # --------------------------------------------------------------------------
    # STEP 3: 80/20 Train-Test Split Evaluation
    # --------------------------------------------------------------------------
    print("\n[Step 3/4] Evaluating Random Forest Regressor on 80/20 Train-Test Split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_filtered, y_target, test_size=0.20, random_state=seed
    )
    print(f"           -> Training Set : {X_train.shape[0]} compounds | Testing Set : {X_test.shape[0]} compounds")

    eval_model = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1)
    eval_model.fit(X_train, y_train)
    y_test_pred = eval_model.predict(X_test)

    r2_val = r2_score(y_test, y_test_pred)
    rmse_val = np.sqrt(mean_squared_error(y_test, y_test_pred))
    mae_val = mean_absolute_error(y_test, y_test_pred)
    print(f"           -> Test Set R^2 Score : {r2_val:.4f}")
    print(f"           -> Test Set RMSE      : {rmse_val:.4f}")
    print(f"           -> Test Set MAE       : {mae_val:.4f}")

    # Show first 5 Actuals vs Predictions from the 392 test compounds
    comparison_df = pd.DataFrame({"Actuals": y_test, "Predictions": y_test_pred})
    print("\n           Sample Test Set Predictions (Actuals vs. Predictions):")
    for idx, row in comparison_df.head(5).iterrows():
        print(f"             Compound Index {idx:4d} : Actual pIC50 = {row['Actuals']:.6f} | Predicted pIC50 = {row['Predictions']:.6f}")

    # --------------------------------------------------------------------------
    # STEP 4: Train Final Production Model on All 1,960 Compounds & Export Pickle
    # --------------------------------------------------------------------------
    print(f"\n[Step 4/4] Training production RandomForestRegressor (n_estimators={n_trees}) on full dataset...")
    prod_model = RandomForestRegressor(n_estimators=n_trees, random_state=seed, n_jobs=-1)
    prod_model.fit(X_filtered, y_target)
    full_preds = prod_model.predict(X_filtered)
    print(
        f"           -> Full Training Fit : R^2 = {r2_score(y_target, full_preds):.4f} | "
        f"MSE = {mean_squared_error(y_target, full_preds):.4f}"
    )

    with open(model_out, "wb") as f_out:
        pickle.dump(prod_model, f_out)
    print(f"\n[SUCCESS] Saved production model to '{model_out}'. You can now run: streamlit run app.py")
    print("=" * 78)
    return prod_model


if __name__ == "__main__":
    train_and_export_alk_model()
