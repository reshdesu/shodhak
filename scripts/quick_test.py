#!/usr/bin/env python3
"""
Quick Test Script - Uses only 10,000 samples for fast testing
This lets you see results in ~2 minutes instead of 30+ minutes
"""

import sys
import subprocess
from pathlib import Path

print("="*70)
print("🚀 QUICK TEST MODE - Using 10,000 samples for fast testing")
print("="*70)
print()

# Step 1: Quick preprocessing
print("STEP 1: Preprocessing (10K samples)...")
print("-"*70)
result = subprocess.run([
    sys.executable, 
    "src/preprocess.py",
    "--max-samples", "10000"
], capture_output=False)

if result.returncode != 0:
    print("❌ Preprocessing failed!")
    sys.exit(1)

print()
print("✓ Preprocessing complete!")
print()

# Step 2: Train deep learning model (quick - just 5 epochs)
print("STEP 2: Training Deep Learning Model (5 epochs for quick test)...")
print("-"*70)

# Create a quick config for testing
import yaml
config_file = Path('config.yaml')
with open(config_file, 'r') as f:
    config = yaml.safe_load(f)

# Reduce epochs for quick test
original_epochs = config['training']['num_epochs']
config['training']['num_epochs'] = 5
config['training']['early_stopping_patience'] = 3

# Save temp config
with open('config_quick.yaml', 'w') as f:
    yaml.dump(config, f)

result = subprocess.run([
    sys.executable,
    "src/train.py",
    "--config", "config_quick.yaml"
], capture_output=False)

if result.returncode != 0:
    print("⚠️  Deep learning training failed (this is optional)")
else:
    print()
    print("✓ Deep Learning model trained!")

print()

# Step 3: Train classical models
print("STEP 3: Training Classical ML Models (fast)...")
print("-"*70)
result = subprocess.run([
    sys.executable,
    "src/train_classical.py"
], capture_output=False)

if result.returncode != 0:
    print("❌ Classical model training failed!")
    sys.exit(1)

print()
print("✓ Classical models trained!")
print()

# Step 4: Compare models
print("STEP 4: Comparing Models...")
print("-"*70)
result = subprocess.run([
    sys.executable,
    "src/model_comparison.py"
], capture_output=False)

if result.returncode != 0:
    print("⚠️  Model comparison failed (needs both models)")

print()
print("="*70)
print("✅ QUICK TEST COMPLETE!")
print("="*70)
print()
print("📁 Check results in:")
print("  • data/models/classical_ml_report.txt")
print("  • data/models/comparison/model_comparison_report.txt")
print("  • data/models/comparison/*.png")
print()
print("💡 To run with FULL dataset (811K samples):")
print("  ./run_full_comparison.sh")
print()
print("="*70)

