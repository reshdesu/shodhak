#!/bin/bash

# Script to download WM-811K dataset from Kaggle

echo "=================================================="
echo "WM-811K Dataset Download Script"
echo "=================================================="
echo ""

# Check if Kaggle API is installed
if ! command -v kaggle &> /dev/null; then
    echo "❌ Kaggle API not found. Installing..."
    uv pip install kaggle
fi

# Check if Kaggle credentials exist
if [ ! -f ~/.kaggle/kaggle.json ]; then
    echo "❌ Kaggle credentials not found!"
    echo ""
    echo "Please follow these steps:"
    echo "1. Go to https://www.kaggle.com/account"
    echo "2. Scroll to 'API' section"
    echo "3. Click 'Create New API Token'"
    echo "4. Move the downloaded kaggle.json to ~/.kaggle/"
    echo "5. Run: chmod 600 ~/.kaggle/kaggle.json"
    echo ""
    exit 1
fi

# Create data directories
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/models

echo "✓ Directories created"
echo ""

# Download dataset
echo "📥 Downloading WM-811K dataset from Kaggle..."
echo "This may take a few minutes..."
echo ""

kaggle datasets download -d qingyi/wm811k-wafer-map -p data/raw/

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Download complete!"
    echo ""
    
    # Extract dataset
    echo "📦 Extracting dataset..."
    unzip -q data/raw/wm811k-wafer-map.zip -d data/raw/
    
    if [ $? -eq 0 ]; then
        echo "✓ Extraction complete!"
        
        # Clean up zip file
        rm data/raw/wm811k-wafer-map.zip
        echo "✓ Cleaned up zip file"
        
        # Check if LSWMD.pkl exists
        if [ -f data/raw/LSWMD.pkl ]; then
            file_size=$(du -h data/raw/LSWMD.pkl | cut -f1)
            echo ""
            echo "=================================================="
            echo "✅ Dataset ready!"
            echo "=================================================="
            echo "File: data/raw/LSWMD.pkl"
            echo "Size: $file_size"
            echo ""
            echo "Next steps:"
            echo "1. Run EDA: jupyter notebook notebooks/eda.ipynb"
            echo "2. Preprocess: uv run python src/preprocess.py"
            echo "3. Train model: uv run python src/train.py"
            echo "=================================================="
        else
            echo "⚠️  Warning: LSWMD.pkl not found in expected location"
            echo "Please check data/raw/ directory"
        fi
    else
        echo "❌ Extraction failed!"
        exit 1
    fi
else
    echo ""
    echo "❌ Download failed!"
    echo "Please check your Kaggle credentials and internet connection."
    exit 1
fi


