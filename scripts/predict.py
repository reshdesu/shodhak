#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy",
#     "scikit-learn",
# ]
# ///
"""
Predict on New Wafer Maps
Usage: uv run scripts/predict.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

if __name__ == "__main__":
    from predict import main
    main()

