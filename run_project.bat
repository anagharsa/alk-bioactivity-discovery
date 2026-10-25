@echo off
echo ============================================================================
echo  ALK COMPUTATIONAL DRUG DISCOVERY - PROJECT LAUNCHER
echo ============================================================================
echo.
echo [1/4] Checking Python installation...
python --version
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not added to PATH!
    echo Please follow Step 1 in README.md to install Python.
    pause
    exit /b 1
)

echo.
echo [2/4] Checking Java installation (required for PaDEL-Descriptor)...
java -version
if %errorlevel% neq 0 (
    echo [ERROR] Java is not installed or not added to PATH!
    echo Please follow Step 2 in README.md to install Eclipse Temurin JDK 17.
    pause
    exit /b 1
)

echo.
echo [3/4] Setting up virtual environment and installing libraries...
if not exist venv (
    python -m venv venv
)
call venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo [4/4] Training/Verifying ALK Random Forest Model and Launching Web App...
python train_alk_model.py
streamlit run app.py
pause
