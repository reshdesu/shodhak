#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy",
#     "scikit-learn",
#     "matplotlib",
#     "seaborn",
#     "pyyaml",
#     "tqdm",
# ]
# ///
"""
Train Classical ML Models
Usage: uv run scripts/classify.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

if __name__ == "__main__":
    from train_classical import main
    main()

