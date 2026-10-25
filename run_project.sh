#!/usr/bin/env bash
set -e
echo "============================================================================"
echo " ALK COMPUTATIONAL DRUG DISCOVERY - PROJECT LAUNCHER"
echo "============================================================================"

echo "[1/4] Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] python3 is not installed! Please see README.md."
    exit 1
fi
python3 --version

echo "[2/4] Checking Java installation (required for PaDEL-Descriptor)..."
if ! command -v java &> /dev/null; then
    echo "[ERROR] java is not installed! Please see README.md."
    exit 1
fi
java -version

echo "[3/4] Creating virtual environment and installing dependencies..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "[4/4] Training/Verifying ALK Random Forest Model and Launching Web App..."
python train_alk_model.py
streamlit run app.py
