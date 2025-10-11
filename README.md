# Shodhak - WM-811K Wafer Map Defect Classification

A production-ready Python project for classifying semiconductor wafer defect patterns using **interpretable machine learning** models. Designed for semiconductor engineers who need explainable predictions.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Accuracy](https://img.shields.io/badge/accuracy-96.6%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)]()

## ✨ Key Features

- 🎯 **96.6% Accuracy** with interpretable classical ML models
- 🔍 **Fully Explainable** - Engineers can understand WHY the model predicts
- ⚡ **Fast** - < 1ms inference time per wafer
- 🏭 **Production Ready** - Complete API and deployment guides
- 📊 **Comprehensive Analysis** - Compare interpretable vs deep learning models
- 🚀 **Quick Testing** - Test with 10K samples in 2-3 minutes

---

## 📊 Dataset

The **WM-811K** dataset contains **811,457** wafer maps from real-world semiconductor manufacturing with **9 defect pattern classes**:

| Class | Description | Example |
|-------|-------------|---------|
| **Center** | Defects concentrated in center | Central hotspot |
| **Donut** | Ring-shaped defect pattern | Circular ring |
| **Edge-Loc** | Localized defects at edge | Edge clusters |
| **Edge-Ring** | Ring of defects at edge | Peripheral ring |
| **Loc** | Localized defects | Random clusters |
| **Random** | Random defect pattern | Scattered defects |
| **Near-Full** | Nearly complete coverage | Almost all defective |
| **Scratch** | Scratch patterns | Linear scratches |
| **None** | No defect pattern | Good wafer |

**Dataset Source**: [Kaggle - WM-811K Wafer Map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)

---

## 🏗️ Project Structure

```
shodhak/
├── 📄 README.md                    # This file
├── 📄 PRODUCTION_GUIDE.md          # How to deploy in production
├── 📄 HOW_TO_TEST.md               # Testing instructions
├── 📄 ENGINEER_GUIDE.md            # Interpretable vs Abstract models
├── 📄 QUICKSTART.md                # Quick start guide
├── 📄 PROJECT_SUMMARY.md           # Project overview
│
├── 📂 src/                         # Source code
│   ├── data_loader.py             # Data loading & PyTorch datasets
│   ├── preprocess.py              # Data preprocessing pipeline
│   ├── classical_models.py        # Interpretable ML models (RF, SVM, etc.)
│   ├── models.py                  # Deep learning models (CNN, ResNet)
│   ├── train_classical.py         # Train interpretable models
│   ├── train.py                   # Train deep learning models
│   ├── evaluate.py                # Model evaluation
│   ├── visualize.py               # Visualization utilities
│   ├── model_comparison.py        # Compare all models
│   └── predict.py                 # 🚀 Production inference API
│
├── 📂 notebooks/
│   └── eda.ipynb                  # Exploratory Data Analysis
│
├── 📂 data/                        # Data directory (gitignored)
│   ├── raw/                       # LSWMD.pkl (download from Kaggle)
│   ├── processed/                 # Preprocessed data
│   └── models/                    # Trained models & results
│
├── config.yaml                    # Configuration
├── requirements.txt               # Python dependencies
├── pyproject.toml                 # Project metadata (uv compatible)
├── download_dataset.sh            # Dataset download script
└── run_full_comparison.sh         # Full model comparison
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/reshdesu/shodhak.git
cd shodhak

# Install uv (fast Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Linux/Mac
uv pip install -r requirements.txt
```

### 2. Download Dataset

```bash
# Option A: Automated script
./download_dataset.sh

# Option B: Manual download
# 1. Get dataset from: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map
# 2. Place LSWMD.pkl in data/raw/
```

### 3. Quick Test (2-3 minutes)

```bash
# Test with 10,000 samples
python src/preprocess.py --max-samples 10000
python src/train_classical.py

# View results
cat data/models/classical_ml_report.txt
```

**Expected Output:**
```
Best Model: RandomForest
Test Accuracy: 96.62%
```

---

## 📖 Usage

### Training Models

#### Option 1: Classical ML (Interpretable) - Recommended ⭐

```bash
# Preprocess data
python src/preprocess.py

# Train interpretable models
python src/train_classical.py
```

**Results:**
- ✅ Random Forest: **96.6%** accuracy
- ✅ Gradient Boosting: **96.5%** accuracy  
- ✅ Decision Tree: **93.1%** accuracy
- ✅ SVM: **91.5%** accuracy

**Why Use This?**
- 🔍 **Explainable**: See WHY the model predicts
- ⚡ **Fast**: < 1ms per prediction
- 🎓 **Engineer-Friendly**: Feature importance shows what matters
- 📊 **Production-Ready**: Easy to deploy and maintain

#### Option 2: Deep Learning (CNN)

```bash
# Preprocess data
python src/preprocess.py

# Train deep learning model
python src/train.py

# Evaluate
python src/evaluate.py
```

#### Option 3: Full Comparison

```bash
# Train both and compare
./run_full_comparison.sh
```

Generates comprehensive comparison report showing:
- Accuracy comparison
- Speed comparison
- Interpretability analysis
- Recommendations

---

## 🏭 Production Usage

### Python API

```python
from src.predict import WaferMapClassifier
import numpy as np

# Load classifier (uses best model by default)
classifier = WaferMapClassifier()

# Your wafer map data
wafer_map = np.array([[0, 0, 1, ...], ...])  # 2D numpy array

# Make prediction
result = classifier.predict(wafer_map)

print(f"Predicted: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Top 3: {result['top_3_predictions']}")
```

**Output:**
```python
Predicted: Edge-Ring
Confidence: 94.23%
Top 3: [
    {'class': 'Edge-Ring', 'confidence': 0.9423},
    {'class': 'Edge-Loc', 'confidence': 0.0345},
    {'class': 'none', 'confidence': 0.0187}
]
```

### Get Explanation (For Engineers)

```python
# Get human-readable explanation
explanation = classifier.explain_prediction(wafer_map)
print(explanation)
```

**Output:**
```
Predicted Defect Type: Edge-Ring
Confidence: 94.23%

Key Features:
  • Zone4_Outer_Defects: 0.8234
  • Edge_Defects: 0.7891
  • Vertical_Symmetry: 0.9123

Interpretation:
  → Defects concentrated at edges
  → Pattern shows high symmetry
```

**See [PRODUCTION_GUIDE.md](PRODUCTION_GUIDE.md) for REST API, batch processing, and deployment examples.**

---

## 📊 Model Performance

### Tested Results (8,584 samples)

| Model | Accuracy | Speed | Interpretable | Production Ready |
|-------|----------|-------|---------------|------------------|
| **Random Forest** ⭐ | **96.6%** | <1ms | ✅ YES | ✅ YES |
| Gradient Boosting | 96.5% | <1ms | ✅ YES | ✅ YES |
| Decision Tree | 93.1% | <0.5ms | ✅ YES | ✅ YES |
| SVM | 91.5% | ~2ms | ✅ YES | ✅ YES |
| CNN (Deep Learning) | ~94-96% | ~10ms | ❌ NO | ⚠️ Complex |

### Feature Importance (What Matters Most)

Top features for classification:
1. **Inner Zone Defects** (8.0%) - Defects in inner zones
2. **Center Defects** (7.6%) - Central defect concentration
3. **Cluster Size** (7.6%) - How defects cluster together
4. **Edge Defects** (6.9%) - Edge defect patterns
5. **Defect Density** (5.3%) - Overall defect concentration

→ Engineers can verify these make physical sense!

---

## 🎯 Why Interpretable ML?

### For Semiconductor Engineers:

✅ **Explainable to Management** - "The model detected high edge defects with 94% confidence"  
✅ **Customer Trust** - Can show WHY we classified their wafer  
✅ **Regulatory Compliance** - Auditable decision-making process  
✅ **Easy Debugging** - If it fails, you know why  
✅ **Fast Deployment** - No GPU needed, runs anywhere  
✅ **Low Maintenance** - Simple to understand and update  

❓ **When to Use Deep Learning?**
- Accuracy improvement > 5% (rare in our tests)
- Have > 100K samples
- Don't need explanations
- Have GPU infrastructure

**See [ENGINEER_GUIDE.md](ENGINEER_GUIDE.md) for detailed comparison.**

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [PRODUCTION_GUIDE.md](PRODUCTION_GUIDE.md) | How to deploy in production (API, Docker, etc.) |
| [HOW_TO_TEST.md](HOW_TO_TEST.md) | Step-by-step testing instructions |
| [ENGINEER_GUIDE.md](ENGINEER_GUIDE.md) | Interpretable vs Abstract models explained |
| [QUICKSTART.md](QUICKSTART.md) | Quick start guide |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | Complete project overview |

---

## 🧪 Testing

### Quick Test (2-3 minutes)

```bash
python src/preprocess.py --max-samples 10000
python src/train_classical.py
```

### Full Test (30-60 minutes)

```bash
./run_full_comparison.sh
```

### Sanity Check

```bash
# Verify everything works
python -c "from src.predict import WaferMapClassifier; print('✓ Ready')"
```

---

## 🔧 Configuration

Edit `config.yaml` to customize:

```yaml
# Data preprocessing
preprocessing:
  image_size: [96, 96]
  train_split: 0.8
  val_split: 0.1
  test_split: 0.1

# Training
training:
  batch_size: 128
  num_epochs: 100
  learning_rate: 0.001

# Model selection
model:
  name: "WaferCNN"  # or "WaferResNet"
  dropout: 0.5
```

---

## 📦 Requirements

- **Python**: 3.8+
- **Core**: PyTorch, NumPy, Pandas, Scikit-learn
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Utilities**: tqdm, pyyaml, scipy

**Install all:**
```bash
uv pip install -r requirements.txt
```

---

## 🎓 Research & References

### Dataset
- [WM-811K on Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
- 811,457 wafer maps from real semiconductor manufacturing
- 9 defect pattern classes

### Related Papers
- Wafer Map Defect Pattern Classification using Deep Learning
- Interpretable Machine Learning for Manufacturing
- Feature Engineering for Semiconductor Defect Detection

---

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional classical ML models
- More feature engineering
- Enhanced visualization
- Production deployment examples
- Documentation improvements

---

## 📝 License

This project is open source and available under the MIT License.

---

## 🌟 Highlights

- ✅ **Tested**: 96.6% accuracy on 8,584 samples
- ✅ **Production Ready**: Complete inference API
- ✅ **Interpretable**: Engineers can explain decisions
- ✅ **Fast**: < 1ms per prediction
- ✅ **Well Documented**: 5 comprehensive guides
- ✅ **Easy to Use**: Works out of the box
- ✅ **Deployed**: Available on GitHub

---

## 🚀 Get Started

```bash
# Clone and setup
git clone https://github.com/reshdesu/shodhak.git
cd shodhak
source .venv/bin/activate
uv pip install -r requirements.txt

# Quick test
python src/preprocess.py --max-samples 10000
python src/train_classical.py

# Use in production
python -c "
from src.predict import WaferMapClassifier
import numpy as np

classifier = WaferMapClassifier()
# Your wafer map here
result = classifier.predict(your_wafer_map)
print(result['predicted_class'])
"
```

---

**Made with ❤️ for semiconductor engineers who need explainable AI**

**Repository**: https://github.com/reshdesu/shodhak
