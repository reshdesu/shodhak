# Shodhak - Wafer Defect Pattern Discovery

Production-ready system for discovering and tracking evolving semiconductor wafer defect patterns.

**Key Innovation:** Uses OPTICS clustering to automatically discover patterns and detect novel defects, without requiring fixed pattern assumptions.

## Quick Start

```bash
# Setup
git clone https://github.com/reshdesu/shodhak.git
cd shodhak
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt

# Download dataset (or place LSWMD.pkl in data/raw/)
./scripts/download_dataset.sh

# Quick test (2-3 minutes with 10K samples)
./shodhak preprocess --max-samples 10000
./shodhak classify

# Or discover patterns automatically (unsupervised)
./shodhak discover
```

## The Problem

**Traditional Classification Assumes:**
- Defect patterns are fixed ("Center", "Donut", "Edge-Ring")
- These patterns never change
- All pattern types are known in advance

**Manufacturing Reality:**
- Patterns EVOLVE as processes change
- NEW unknown patterns emerge
- Pattern signatures DRIFT over time
- Cannot assume patterns are static

## The Solution

**Three complementary approaches:**

### 1. Pattern Discovery (OPTICS) - For Unknown/Evolving Patterns

```bash
./shodhak discover
```

**What it does:**
- Automatically discovers N pattern groups (no labels needed)
- Identifies novel/anomalous wafers
- Handles pattern evolution
- Flags unknown defects for engineer review

**Results:**
- Discovered: 8 distinct pattern groups
- Noise points: 81.8% (novel or no-pattern wafers)
- Silhouette score: 0.76 (excellent)

**Use when:** Patterns can change, new defects emerge, no labels available

### 2. Classical ML Classification - For Known Patterns

```bash
./shodhak classify
```

**What it does:**
- Trains interpretable models (Random Forest, Gradient Boosting, SVM, Decision Tree)
- Provides feature importance (what matters)
- Fast inference (< 1ms)
- Explainable predictions

**Results:**
- Best model: GradientBoosting
- F1 Score: 97.1%
- Accuracy: 97.4%

**Use when:** Patterns are stable, need exact labels, require explanations

### 3. Deep Learning (CNN) - For Maximum Accuracy

```bash
./shodhak deep
```

**What it does:**
- CNN with 5M parameters
- End-to-end learning from raw images
- Highest potential accuracy

**Use when:** Accuracy critical, have GPU, don't need explanations

## Project Structure

```
shodhak/
├── README.md                     # This file
├── shodhak.py                    # Main CLI interface
├── config.yaml                   # Configuration
├── requirements.txt              # Dependencies
├── pyproject.toml                # Project metadata
│
├── docs/                         # Documentation
│   ├── quickstart.md            # Quick start guide
│   ├── production_guide.md      # Production deployment
│   ├── pattern_discovery.md     # Pattern discovery guide
│   ├── engineer_guide.md        # For semiconductor engineers
│   ├── architecture.md          # Architecture decisions
│   └── testing.md               # Testing guide
│
├── scripts/                      # Executable scripts
│   ├── download_dataset.sh      # Download WM-811K dataset
│   ├── run_full_comparison.sh   # Compare all models
│   └── quick_test.py            # Quick functionality test
│
├── src/                          # Source code
│   ├── data_loader.py           # Data loading utilities
│   ├── preprocess.py            # Data preprocessing
│   │
│   ├── pattern_discovery.py    # OPTICS pattern discovery
│   ├── classical_models.py     # Classical ML models
│   ├── models.py                # Deep learning models
│   │
│   ├── train_classical.py      # Train classical ML
│   ├── train.py                 # Train deep learning
│   ├── comprehensive_evaluation.py  # Full evaluation
│   │
│   ├── predict.py               # Production inference
│   ├── model_comparison.py      # Model comparison
│   ├── evaluate.py              # Evaluation utilities
│   └── visualize.py             # Visualization tools
│
├── notebooks/                    # Jupyter notebooks
│   └── eda.ipynb                # Exploratory analysis
│
├── data/                         # Data (gitignored)
│   ├── raw/                     # LSWMD.pkl
│   ├── processed/               # Preprocessed data
│   └── models/                  # Trained models
│
└── hooks/                        # Git hooks
    ├── pre-commit               # Enforce code standards
    └── install.sh               # Install hooks
```

## Main Commands (UV Scripts)

```bash
# Data preparation
uv run preprocess                    # Full dataset
uv run preprocess-quick              # Quick test (10K samples)

# Pattern discovery (unsupervised)
uv run discover                      # Find patterns automatically

# Classical ML (supervised, interpretable)
uv run classify                      # Train RF, GB, SVM, DT

# Deep learning (supervised, high accuracy)
uv run deep                          # Train CNN

# Evaluation
uv run evaluate                      # Comprehensive evaluation

# Production inference
uv run predict                       # Classify new wafers

# Quick test (all-in-one)
uv run test-quick                    # Preprocess + classify (2-3 min)

# Dataset download
uv run download                      # Download WM-811K from Kaggle
```

## Performance

| Approach | F1 Score | Accuracy | Speed | Interpretable | Handles Novel Patterns |
|----------|----------|----------|-------|---------------|------------------------|
| **OPTICS Discovery** | N/A | N/A | <1ms | YES | **YES** |
| GradientBoosting | 97.1% | 97.4% | <1ms | YES | NO |
| RandomForest | 96.6% | 97.0% | <1ms | YES | NO |
| DecisionTree | 94.4% | 94.1% | <1ms | YES | NO |
| SVM | 92.5% | 91.5% | 2ms | YES | NO |
| CNN | ~95% | ~96% | 10ms | NO | NO |

## Production Usage

### Pattern Discovery (Recommended for Production)

```python
from src.pattern_discovery import WaferPatternDiscovery

# Load model
model = WaferPatternDiscovery.load('data/models/pattern_discovery_model.pkl')

# Analyze wafer
result = model.predict_pattern(wafer_map)

if result['is_novel_pattern']:
    # FLAG: Unknown pattern detected
    alert_engineers(wafer_id, result['similar_wafers'])
else:
    # Known pattern
    process_as_pattern(result['cluster_id'], confidence=result['confidence'])
```

### Classification (For Labeled, Stable Patterns)

```python
from src.predict import WaferMapClassifier

classifier = WaferMapClassifier()  # Uses best model
result = classifier.predict(wafer_map)

print(f"Class: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Dataset

**WM-811K:** 811,457 wafer maps from real semiconductor manufacturing

Source: [Kaggle WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)

Traditional labels: Center, Donut, Edge-Loc, Edge-Ring, Loc, Random, Near-full, Scratch, None

**Note:** These labels are reference only. Pattern discovery doesn't require them.

## Documentation

Complete guides in `docs/`:

- **quickstart.md** - Get started in 5 minutes
- **pattern_discovery.md** - How to discover and track patterns
- **production_guide.md** - Deploy to production
- **engineer_guide.md** - For semiconductor engineers
- **architecture.md** - Why this approach
- **testing.md** - Testing procedures

## Key Features

- **Automatic pattern discovery** - No manual labeling
- **Novel pattern detection** - Flags unknown defects
- **Pattern evolution tracking** - Adapts to changes
- **Multiple approaches** - Discovery, classical ML, deep learning
- **Production ready** - Complete inference API
- **Well documented** - Comprehensive guides
- **Clean code** - Pre-commit hooks enforce standards

## Requirements

- Python 3.8+
- Core: PyTorch, Scikit-learn, NumPy, Pandas
- Visualization: Matplotlib, Seaborn
- Clustering: OPTICS (built into sklearn)

Install: `uv pip install -r requirements.txt`

## Development

```bash
# Install git hooks (enforces no emoji/symbols)
./hooks/install.sh

# Run tests
python shodhak.py preprocess --max-samples 10000
python shodhak.py classify

# Full evaluation
python shodhak.py evaluate
```

## Architecture Decision

**Why OPTICS over traditional classification?**

See `docs/architecture.md` for detailed reasoning.

**Summary:** Manufacturing patterns evolve. OPTICS discovers patterns automatically and detects novel defects, while traditional classification assumes patterns are fixed forever.

**Best practice:** Use BOTH
- OPTICS for novelty detection and evolution tracking
- Classical ML for stable, well-understood patterns

## License

MIT License - Open source

## Repository

https://github.com/reshdesu/shodhak

---

**Built for real-world semiconductor manufacturing where patterns evolve**
