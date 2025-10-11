#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy",
#     "pandas",
#     "pyyaml",
#     "scipy",
#     "tqdm",
#     "scikit-learn",
# ]
# ///
"""
Preprocess WM-811K Dataset
Usage: uv run scripts/preprocess.py [--max-samples 10000]
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

if __name__ == "__main__":
    import argparse
    from preprocess import preprocess_data
    import data_loader
    
    parser = argparse.ArgumentParser(description='Preprocess WM-811K Dataset')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='Maximum samples to process (for quick testing)')
    args = parser.parse_args()
    
    if args.max_samples:
        print(f"\nQuick test mode: Processing only {args.max_samples} samples\n")
        original_func = data_loader.extract_wafer_maps_and_labels
        def quick_extract(*args_inner, **kwargs_inner):
            kwargs_inner['max_samples'] = args.max_samples
            return original_func(*args_inner, **kwargs_inner)
        data_loader.extract_wafer_maps_and_labels = quick_extract
    
    preprocess_data()

