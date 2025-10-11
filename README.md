# Shodhak - WM-811K Wafer Map Defect Classification

A comprehensive Python project for analyzing and classifying semiconductor wafer defect patterns using the WM-811K dataset from Kaggle.

## Dataset

The WM-811K (Wafer Map 811K) dataset contains 811,457 wafer maps collected from real-world semiconductor manufacturing. The dataset includes 9 defect pattern classes:

- **Center**: Defects concentrated in the center
- **Donut**: Ring-shaped defect pattern
- **Edge-Loc**: Localized defects at the edge
- **Edge-Ring**: Ring of defects at the edge
- **Loc**: Localized defects
- **Random**: Random defect pattern
- **Near-Full**: Nearly complete defect coverage
- **Scratch**: Scratch patterns
- **None**: No defect pattern

**Dataset Source**: [Kaggle - WM-811K Wafer Map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)

## Project Structure

```
shodhak/
├── data/                   # Data directory (gitignored)
│   ├── raw/               # Raw downloaded data
│   ├── processed/         # Preprocessed data
│   └── models/            # Saved models
├── src/                   # Source code
│   ├── data_loader.py    # Data loading utilities
│   ├── preprocess.py     # Data preprocessing
│   ├── models.py         # Model architectures
│   ├── train.py          # Training script
│   ├── evaluate.py       # Evaluation script
│   └── visualize.py      # Visualization utilities
├── notebooks/             # Jupyter notebooks
│   └── eda.ipynb         # Exploratory Data Analysis
├── config.yaml           # Configuration file
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Installation

1. Clone the repository or navigate to the project directory

2. Install `uv` (if not already installed):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

3. Create a virtual environment and install dependencies:
```bash
uv venv
source .venv/bin/activate  # On Linux/Mac
uv pip install -r requirements.txt
```

Alternatively, use `uv` to run commands directly without activating:
```bash
uv run python src/preprocess.py
```

4. Download the dataset from Kaggle:
   - Install Kaggle API: `uv pip install kaggle`
   - Set up Kaggle credentials (place `kaggle.json` in `~/.kaggle/`)
   - Download dataset: `kaggle datasets download -d qingyi/wm811k-wafer-map -p data/raw/`
   - Extract: `unzip data/raw/wm811k-wafer-map.zip -d data/raw/`

## Usage

### 1. Exploratory Data Analysis
```bash
jupyter notebook notebooks/eda.ipynb
```

### 2. Preprocess Data
```bash
uv run python src/preprocess.py
```

### 3. Train Model
```bash
uv run python src/train.py
```

### 4. Evaluate Model
```bash
uv run python src/evaluate.py --model_path data/models/best_model.pth
```

### 5. Visualize Results
```bash
uv run python src/visualize.py
```

## Model Architecture

The project implements a Convolutional Neural Network (CNN) architecture optimized for wafer map classification:
- Multiple convolutional layers with batch normalization
- MaxPooling for spatial dimension reduction
- Dropout for regularization
- Fully connected layers for classification

## Features

- **Data Loading**: Efficient loading and handling of wafer map data
- **Preprocessing**: Normalization, resizing, and data augmentation
- **Class Imbalance Handling**: Weighted loss function for imbalanced classes
- **Model Training**: CNN-based classification with training/validation split
- **Evaluation**: Comprehensive metrics (accuracy, precision, recall, F1-score)
- **Visualization**: Wafer map visualization, confusion matrices, training curves

## Requirements

- Python 3.8+
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Seaborn

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.

## References

- Dataset: [WM-811K on Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
- Related Papers: See research section in documentation

