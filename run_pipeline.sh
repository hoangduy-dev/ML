#!/bin/bash
set -e  # Exit immediately if a command exits with a non-zero status

# Get the directory where the script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
CODE_DIR="$SCRIPT_DIR/code"

echo "========================================================"
echo "   Liquidity Risk Prediction Pipeline w/ Run Automation"
echo "========================================================"

# Activate Virtual Environment
if [ -f "$CODE_DIR/venv/bin/activate" ]; then
    echo "Activating virtual environment..."
    source "$CODE_DIR/venv/bin/activate"
elif [ -f "$CODE_DIR/.venv/bin/activate" ]; then
     echo "Activating virtual environment (.venv)..."
    source "$CODE_DIR/.venv/bin/activate"
else
    echo "WARNING: Virtual environment not found. Proceeding with system Python..."
    # In Colab/Docker, we might just be using the system environment.
fi

# Change to code directory for execution context
cd "$CODE_DIR"

# Install requirements if needed (silent check could be added, but skipping for speed unless requested)
# pip install -r requirements.txt

echo "--------------------------------------------------------"
echo "Step 0: Generating/Simulating Data (reverse_engineer_data.py)"
python reverse_engineer_data.py
echo "Status: DONE"

echo "--------------------------------------------------------"
echo "Step 1: Data Preparation (Prog I)"
python Prog_I_Building_Dataset_From_Collected_Data.py
echo "Status: DONE"

echo "--------------------------------------------------------"
echo "Step 2: Factor Analysis & Feature Selection (Prog II)"
python Prog_II_Factor_Analysis_and_Feature_Selection.py
echo "Status: DONE"

echo "--------------------------------------------------------"
echo "Step 3: Model Building & Evaluation (Prog III)"
python Prog_III_Model_Building_and_Evaluation.py
echo "Status: DONE"

echo "========================================================"
echo "Pipeline Finished Successfully!"
echo "Results should be available in the data/results/ directory."
echo "========================================================"
