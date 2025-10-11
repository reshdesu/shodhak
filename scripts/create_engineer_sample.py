#!/usr/bin/env python3
"""
Create Engineer Sample Dataset

Creates a small sample of wafer data for engineers to use in the
pattern management app. This avoids needing the full 300MB dataset.
"""

import pickle
import numpy as np
from pathlib import Path


def create_sample(full_data_path, output_path, sample_size=100):
    """Create small sample from full dataset"""
    
    print(f"Loading full dataset from {full_data_path}...")
    with open(full_data_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"Full dataset: {len(data['X_train'])} wafers")
    
    # Random sample
    indices = np.random.choice(len(data['X_train']), 
                              min(sample_size, len(data['X_train'])), 
                              replace=False)
    
    # Create sample
    engineer_data = {
        'X_train': data['X_train'][indices],
        'y_train': data['y_train'][indices] if 'y_train' in data else None
    }
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(engineer_data, f)
    
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nCreated engineer sample:")
    print(f"  Samples: {sample_size}")
    print(f"  Location: {output_path}")
    print(f"  Size: {file_size_mb:.1f} MB")
    print(f"\nThis sample can be shared with engineers for the management app.")


if __name__ == "__main__":
    # Paths
    project_root = Path(__file__).parent.parent
    full_data = project_root / 'data/processed/preprocessed_data.pkl'
    engineer_sample = project_root / 'data/processed/engineer_sample.pkl'
    
    if not full_data.exists():
        print(f"Error: Full dataset not found at {full_data}")
        print("Run: uv run shodhak.py preprocess")
    else:
        create_sample(full_data, engineer_sample, sample_size=100)

