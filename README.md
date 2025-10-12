# Shodhak - Wafer Defect Pattern Discovery

**Unsupervised pattern discovery for semiconductor wafer defects using OPTICS clustering.**

Handles the real-world scenario where defect patterns evolve, change, and new unknown patterns emerge.

## The Problem

Traditional wafer defect classification assumes:
- Patterns are fixed ("Center", "Donut", "Edge-Ring")
- All defect types are known in advance
- Patterns never change

**Reality:** Manufacturing processes evolve, new defects emerge, patterns drift over time.

## The Solution: OPTICS Pattern Discovery

**OPTICS** (Ordering Points To Identify the Clustering Structure)

Automatically:
- Discovers natural pattern groups (no need to specify how many)
- Identifies novel/anomalous wafers (flags unknown defects)
- Handles varying densities (rare and common defects)
- No labels required

## Quick Start

```bash
# Setup
git clone https://github.com/reshdesu/shodhak.git
cd shodhak
uv sync

# Download dataset
./scripts/download_dataset.sh

# Discover patterns (unsupervised, no labels needed)
uv run shodhak.py discover
```

## Usage

### Discover Patterns

```bash
# Unsupervised: Pure data-driven discovery
uv run shodhak.py discover --auto-tune

# Semi-supervised: Use existing labels to guide optimization
uv run shodhak.py discover --auto-tune --use-labels

# Manual parameters (skip auto-tuning)
uv run shodhak.py discover --no-auto-tune --min-samples 50 --xi 0.05
```

**Output:**
```
Discovered 8 distinct pattern groups
Noise points: 5,614 (81.8%)
Silhouette score: 0.76 (excellent)

Pattern 0: 1,378 wafers (20.1%)
Pattern 1: 371 wafers (5.4%)
Pattern 2: 165 wafers (2.4%)
...
```

### Analyze New Wafers

```python
from src.pattern_discovery import WaferPatternDiscovery

# Load discovered patterns
model = WaferPatternDiscovery.load('data/models/pattern_discovery_model.pkl')

# Analyze new wafer
result = model.predict_pattern(new_wafer_map)

if result['is_novel_pattern']:
    # Unknown defect - flag for engineer review
    print(f"ALERT: Novel pattern detected!")
    print(f"Similar to wafers: {result['similar_wafers']}")
else:
    # Known pattern
    print(f"Pattern Group: {result['cluster_id']}")
    print(f"Confidence: {result['confidence']:.2%}")
```

### Preprocess Data

```bash
# Full dataset
uv run shodhak.py preprocess

# Quick test (10K samples)
uv run shodhak.py preprocess --max-samples 10000
```

## How It Works

1. **Extract Features** - 20 spatial features from each wafer map
   - Defect density, center of mass, symmetry
   - Zone-based counts, cluster analysis
   - No manual feature engineering

2. **OPTICS Clustering** - Discover natural groupings
   - Automatically finds N pattern clusters
   - Identifies noise points (novel patterns)
   - No need to specify cluster count

3. **Pattern Analysis** - For each new wafer
   - Match to known pattern OR flag as novel
   - Find similar historical wafers
   - Confidence scoring

## Results

**Pattern Discovery:**
- 8 distinct pattern groups discovered
- 81.8% noise (mostly good wafers + rare defects)
- Silhouette score: 0.76 (excellent separation)
- No manual labeling required

**Novel Detection:**
- Automatically flags unknown patterns
- Provides similar wafer examples for review
- Confidence-based thresholds

## Commands

```bash
# Preprocess dataset
uv run shodhak.py preprocess

# Discover patterns (main feature)
uv run shodhak.py discover

# View help
uv run shodhak.py --help
```

## Project Structure

```
shodhak/
├── README.md
├── shodhak.py                    # CLI (Click + UV script)
├── config.yaml
├── pyproject.toml
│
├── app/                          # Streamlit web interface
│   ├── main.py                   # Pattern management UI
│   ├── config.yaml               # User roles
│   └── database_config.yaml      # Database settings
│
├── docs/                         # Documentation
│   ├── ARCHITECTURE.md
│   ├── DATABASE.md
│   ├── ENGINEER_APP.md
│   ├── OPTIMIZATION.md
│   ├── PATTERN_CAUSES.md
│   ├── PATTERN_DISCOVERY.md
│   └── SEMI_SUPERVISED.md
│
├── scripts/
│   ├── download_dataset.sh
│   └── migrate_to_database.py
│
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── pattern_discovery.py      # OPTICS implementation (MAIN)
│   ├── features.py
│   ├── database.py
│   ├── permissions.py
│   ├── audit_log.py
│   └── visualize.py
│
├── notebooks/
│   └── eda.ipynb
│
└── data/ (gitignored)
    ├── raw/LSWMD.pkl
    ├── processed/
    ├── db/shodhak.db
    ├── knowledge/pattern_causes.yaml
    └── models/pattern_discovery/
```

## Dataset

**WM-811K**: 811,457 wafer maps from real semiconductor manufacturing

Source: [Kaggle WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)

## Key Features

- **Unsupervised** - No labels required
- **Automatic** - Discovers patterns without human input
- **Novel Detection** - Flags unknown defects
- **Adaptable** - Re-cluster to track pattern evolution
- **Fast** - Pattern discovery in minutes
- **Explainable** - Shows similar historical examples

## Why OPTICS?

See `docs/architecture.md` for detailed reasoning.

**Summary:** Manufacturing patterns aren't fixed. OPTICS discovers patterns as they exist today and detects when something new appears. Traditional classification fails when patterns evolve.

## Requirements

- Python 3.9+
- Scikit-learn (includes OPTICS)
- NumPy, Pandas, Matplotlib
- UV package manager

Install: `uv sync`

## Documentation

- `SETUP_GUIDE.md` - Complete setup and deployment guide
- `docs/ARCHITECTURE.md` - Architecture decisions
- `docs/PATTERN_DISCOVERY.md` - Pattern discovery guide
- `docs/OPTIMIZATION.md` - Parameter tuning
- `docs/SEMI_SUPERVISED.md` - Semi-supervised learning
- `docs/PATTERN_CAUSES.md` - Root cause diagnosis system
- `docs/ENGINEER_APP.md` - Web app usage guide
- `docs/DATABASE.md` - Database configuration

## License

MIT License

## Repository

https://github.com/reshdesu/shodhak

---

**Focus:** Pattern discovery for evolving semiconductor defect signatures
