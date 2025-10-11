# Quick Start Guide - Shodhak

This guide will help you get started with the WM-811K Wafer Map Classification project quickly.

## Prerequisites

- Python 3.8 or higher
- `uv` package manager (fast Python package installer)
- Kaggle account and API credentials

## Installation Steps

### 1. Install `uv` (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Setup Kaggle Credentials

1. Go to https://www.kaggle.com/account
2. Scroll to 'API' section
3. Click 'Create New API Token'
4. Move the downloaded `kaggle.json` to `~/.kaggle/`
5. Set permissions:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Setup Project

```bash
# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Linux/Mac
# Or on Windows: .venv\Scripts\activate

# Install all dependencies
uv pip install -r requirements.txt
```

### 4. Download Dataset

```bash
# Run the download script
./download_dataset.sh

# Or manually:
uv pip install kaggle
kaggle datasets download -d qingyi/wm811k-wafer-map -p data/raw/
unzip data/raw/wm811k-wafer-map.zip -d data/raw/
```

## Usage Workflow

### Step 1: Exploratory Data Analysis (Optional but Recommended)

```bash
# Start Jupyter notebook
jupyter notebook notebooks/eda.ipynb
```

This will open an interactive notebook where you can:
- Visualize wafer maps
- Analyze class distribution
- Understand data characteristics

### Step 2: Preprocess Data

```bash
uv run python src/preprocess.py
```

This will:
- Load raw data from `data/raw/LSWMD.pkl`
- Normalize and resize wafer maps to 96x96
- Split data into train/val/test sets (80/10/10)
- Handle class imbalance
- Save processed data to `data/processed/`

Expected output: `data/processed/preprocessed_data.pkl`

### Step 3: Train Model

```bash
uv run python src/train.py
```

This will:
- Load preprocessed data
- Create CNN model with ~2M parameters
- Train with weighted loss for class imbalance
- Use early stopping and learning rate scheduling
- Save best model to `data/models/best_model.pth`

Training takes approximately:
- **CPU**: 2-4 hours
- **GPU (CUDA)**: 20-40 minutes

### Step 4: Evaluate Model

```bash
uv run python src/evaluate.py
```

This will:
- Load best model from training
- Evaluate on test set
- Generate classification report
- Create confusion matrices
- Plot per-class accuracy
- Save visualizations to `data/models/`

### Step 5: Visualize Results

```bash
uv run python src/visualize.py
```

This will create various visualizations:
- Sample wafer maps by class
- Class distribution plots
- Training history curves
- Misclassified examples

All plots saved to `data/models/visualizations/`

## Using `uv run` (No Virtual Environment Activation)

You can run any script without activating the virtual environment:

```bash
# Preprocess
uv run python src/preprocess.py

# Train
uv run python src/train.py

# Evaluate
uv run python src/evaluate.py

# Visualize
uv run python src/visualize.py
```

## Configuration

Edit `config.yaml` to customize:
- Image size (default: 96x96)
- Batch size (default: 128)
- Learning rate (default: 0.001)
- Number of epochs (default: 100)
- Model architecture
- Data splits

## Expected Results

With default settings, you should achieve:
- **Overall Accuracy**: 85-95%
- **Training Time**: 20-40 minutes (GPU) or 2-4 hours (CPU)
- **Model Size**: ~20MB

## Troubleshooting

### Issue: Kaggle credentials not found
**Solution**: Make sure `kaggle.json` is in `~/.kaggle/` with correct permissions (600)

### Issue: CUDA out of memory
**Solution**: Reduce `batch_size` in `config.yaml` (try 64 or 32)

### Issue: Dataset not found
**Solution**: Run `./download_dataset.sh` or download manually from Kaggle

### Issue: Import errors
**Solution**: Make sure all dependencies are installed: `uv pip install -r requirements.txt`

## Next Steps

After completing the basic workflow:

1. **Experiment with hyperparameters** - Edit `config.yaml`
2. **Try different models** - Check `src/models.py` for WaferResNet
3. **Data augmentation** - Enable in `config.yaml`
4. **Fine-tuning** - Adjust learning rate and optimizer settings

## Project Structure

```
shodhak/
├── data/                      # Data directory (gitignored)
│   ├── raw/                  # Raw LSWMD.pkl
│   ├── processed/            # Preprocessed data
│   └── models/               # Trained models & results
├── src/                      # Source code
│   ├── data_loader.py       # Data loading utilities
│   ├── preprocess.py        # Preprocessing script
│   ├── models.py            # Model architectures
│   ├── train.py             # Training script
│   ├── evaluate.py          # Evaluation script
│   └── visualize.py         # Visualization utilities
├── notebooks/                # Jupyter notebooks
│   └── eda.ipynb            # Exploratory analysis
├── config.yaml              # Configuration
├── requirements.txt         # Dependencies
├── pyproject.toml          # Project metadata
└── download_dataset.sh     # Dataset download script
```

## Support

For issues or questions:
1. Check the main `README.md`
2. Review the code comments in `src/` files
3. Inspect `config.yaml` for available options

Happy analyzing! 🔬


