#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy",
#     "scikit-learn",
#     "pandas",
#     "scipy",
#     "tqdm",
# ]
# ///
"""
Comprehensive Evaluation with Cross-Validation
Usage: uv run scripts/evaluate.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

if __name__ == "__main__":
    from comprehensive_evaluation import main
    main()

