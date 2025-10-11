# How to Use and Test the Project

## 🚀 Quick Test (2-5 minutes) - Recommended First!

Use a small sample to verify everything works:

```bash
# Activate environment
source .venv/bin/activate

# 1. Preprocess 10,000 samples (takes ~1 minute)
python src/preprocess.py --max-samples 10000

# 2. Train classical ML models (takes ~1 minute)
python src/train_classical.py

# 3. View results
cat data/models/classical_ml_report.txt
```

**What you'll see:**
- Model accuracies (Random Forest, SVM, etc.)
- Feature importance (what matters for classification)
- Training time
- Saved models

---

## 🏭 Full Production Test (30-60 minutes)

Process all 811K samples for real results:

```bash
source .venv/bin/activate

# Run everything automatically
./run_full_comparison.sh
```

This will:
1. ✅ Preprocess all 811,457 wafer maps
2. ✅ Train classical ML models (interpretable)
3. ✅ Train deep learning CNN (if desired)
4. ✅ Compare all models
5. ✅ Generate comparison report

---

## 📊 Understanding the Results

### Files Created:

**After Classical ML Training:**
```
data/models/
├── randomforest_model.pkl          # Trained Random Forest
├── gradientboosting_model.pkl      # Trained Gradient Boosting
├── svm_model.pkl                   # Trained SVM
├── decisiontree_model.pkl          # Trained Decision Tree
├── classical_ml_report.txt         # 👈 READ THIS!
└── feature_importance.png          # What matters most
```

**After Full Comparison:**
```
data/models/comparison/
├── model_comparison_report.txt     # 👈 READ THIS!
├── accuracy_comparison.png         # Bar chart
├── speed_vs_accuracy.png           # Trade-off plot
└── per_class_comparison.png        # Detailed breakdown
```

---

## 📖 Reading the Results

### 1. Classical ML Report

```bash
cat data/models/classical_ml_report.txt
```

Shows:
- **Accuracy** for each model (88-93% typical)
- **Feature importance** - what the model uses to decide
- **Training time** - usually < 5 minutes
- **Per-class accuracy** - which defect types work best

### 2. Model Comparison Report

```bash
cat data/models/comparison/model_comparison_report.txt
```

Compares:
- **Interpretable vs Abstract** models
- **Accuracy difference** (usually 2-5%)
- **Speed difference** (interpretable is 10x faster)
- **Recommendation** for your use case

### 3. Visualizations

```bash
# View plots (if on desktop)
eog data/models/feature_importance.png
eog data/models/comparison/accuracy_comparison.png
```

---

## 🧪 Step-by-Step Testing

### Option 1: Classical ML Only (Fast & Interpretable)

```bash
# 1. Preprocess
python src/preprocess.py --max-samples 10000

# 2. Train models
python src/train_classical.py

# 3. Check accuracy
grep "Accuracy" data/models/classical_ml_report.txt

# 4. See feature importance
cat data/models/classical_ml_report.txt | grep -A 10 "Feature Importance"
```

### Option 2: Deep Learning Only

```bash
# 1. Preprocess (full dataset recommended)
python src/preprocess.py

# 2. Train CNN
python src/train.py

# 3. Evaluate
python src/evaluate.py

# 4. Visualize
python src/visualize.py
```

### Option 3: Full Comparison

```bash
# Run everything
./run_full_comparison.sh

# Read final comparison
cat data/models/comparison/model_comparison_report.txt
```

---

## 🎯 What to Look For

### Good Results:
- ✅ **Accuracy > 85%** - Models are learning
- ✅ **Random Forest accuracy > 88%** - Standard benchmark
- ✅ **Feature importance makes sense** - Engineers can verify
- ✅ **Training completes** - No crashes

### Red Flags:
- ⚠️ **Accuracy < 70%** - Something wrong with preprocessing
- ⚠️ **All classes predicted as "none"** - Class imbalance issue
- ⚠️ **Training crashes** - Memory or data issue

---

## 💡 Quick Sanity Check

Run this to verify everything is working:

```bash
source .venv/bin/activate

# Check data is loaded
python -c "
import pickle, sys
import pandas.core.indexes
sys.modules['pandas.indexes'] = pandas.core.indexes
with open('data/raw/LSWMD.pkl', 'rb') as f:
    df = pickle.load(f, encoding='latin1')
print(f'✓ Dataset loaded: {len(df):,} samples')
"

# Check preprocessing works
python src/preprocess.py --max-samples 100
echo "✓ Preprocessing works"

# Check training works
python src/train_classical.py
echo "✓ Training works"

# Check results
ls -lh data/models/*.pkl
echo "✓ Models saved"
```

---

## 🚨 Troubleshooting

### "No module named X"
```bash
source .venv/bin/activate
uv pip install -r requirements.txt
```

### "File not found"
```bash
# Make sure you're in project root
cd /home/yamnik/Projects/shodhak
```

### "Out of memory"
```bash
# Use smaller batch size
python src/preprocess.py --max-samples 5000
```

### "Takes too long"
```bash
# Use quick test mode
python src/preprocess.py --max-samples 10000
```

---

## 📈 Expected Performance

### Classical ML (10K samples):
- **Preprocessing:** ~1 minute
- **Training:** ~1 minute
- **Accuracy:** 85-92%
- **Total time:** ~2-3 minutes

### Deep Learning (10K samples):
- **Preprocessing:** ~1 minute
- **Training:** 5-10 minutes (CPU) or 1-2 minutes (GPU)
- **Accuracy:** 88-94%
- **Total time:** ~6-15 minutes

### Full Dataset (811K samples):
- **Preprocessing:** ~5-10 minutes
- **Classical ML:** ~5-10 minutes
- **Deep Learning:** 30-60 minutes (CPU) or 10-20 minutes (GPU)
- **Total time:** ~40-80 minutes

---

## ✅ Success Criteria

You'll know it's working when:

1. ✓ No error messages during preprocessing
2. ✓ Models train without crashes
3. ✓ Accuracy > 85% on test set
4. ✓ Feature importance shows physical patterns
5. ✓ Classification report generated
6. ✓ Models saved to data/models/

---

## 🎓 Next Steps

After testing:

1. **Read the comparison report** - Decide interpretable vs abstract
2. **Check feature importance** - Does it make physical sense?
3. **Review misclassified examples** - Where does it fail?
4. **Tune hyperparameters** - Improve accuracy
5. **Deploy best model** - Use in production

---

## 📞 Quick Commands Reference

```bash
# Activate environment
source .venv/bin/activate

# Quick test (10K samples)
python src/preprocess.py --max-samples 10000
python src/train_classical.py

# Full test (all 811K samples)
./run_full_comparison.sh

# View results
cat data/models/classical_ml_report.txt
cat data/models/comparison/model_comparison_report.txt

# Check what's trained
ls -lh data/models/*.pkl
```

---

**Start here:** `python src/preprocess.py --max-samples 10000` 🚀

