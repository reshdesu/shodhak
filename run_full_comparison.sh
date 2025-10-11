#!/bin/bash

# Full comparison script for semiconductor engineers
# Trains both interpretable and abstract models, then compares them

echo "=========================================================================="
echo "FULL MODEL COMPARISON FOR SEMICONDUCTOR ENGINEERS"
echo "=========================================================================="
echo ""
echo "This script will:"
echo "  1. Train interpretable models (Classical ML)"
echo "  2. Use existing deep learning model (Abstract)"
echo "  3. Compare accuracy, speed, and interpretability"
echo "  4. Provide recommendations"
echo ""
echo "=========================================================================="
echo ""

# Activate virtual environment
source .venv/bin/activate

# Step 1: Train classical models
echo "STEP 1: Training Interpretable Models (Classical ML)"
echo "----------------------------------------------------------------------"
python src/train_classical.py

if [ $? -ne 0 ]; then
    echo "❌ Classical model training failed!"
    exit 1
fi

echo ""
echo "✓ Classical models trained successfully"
echo ""

# Step 2: Compare all models
echo "STEP 2: Comparing Interpretable vs Abstract Models"
echo "----------------------------------------------------------------------"
python src/model_comparison.py

if [ $? -ne 0 ]; then
    echo "❌ Model comparison failed!"
    exit 1
fi

echo ""
echo "=========================================================================="
echo "✅ COMPLETE!"
echo "=========================================================================="
echo ""
echo "Check results in:"
echo "  data/models/comparison/model_comparison_report.txt"
echo "  data/models/comparison/accuracy_comparison.png"
echo "  data/models/comparison/speed_vs_accuracy.png"
echo ""
echo "=========================================================================="

