#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy",
#     "scikit-learn",
#     "matplotlib",
#     "seaborn",
#     "tqdm",
# ]
# ///
"""
Discover Patterns with OPTICS
Usage: uv run scripts/discover.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

if __name__ == "__main__":
    from pattern_discovery import main
    main()

