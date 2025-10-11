#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""
Shodhak CLI - Simple interface to run common tasks

Usage:
    uv run shodhak.py discover     - Discover patterns with OPTICS
    uv run shodhak.py classify     - Train classical ML models
    uv run shodhak.py evaluate     - Comprehensive evaluation
"""

import sys
import subprocess
from pathlib import Path

project_root = Path(__file__).parent

commands = {
    'discover': 'python src/pattern_discovery.py',
    'classify': 'python src/train_classical.py',
    'evaluate': 'python src/comprehensive_evaluation.py',
    'preprocess': 'python src/preprocess.py',
    'predict': 'python src/predict.py',
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        print("Shodhak CLI")
        print("\nAvailable commands:")
        for cmd in commands:
            print(f"  uv run shodhak.py {cmd}")
        sys.exit(1)
    
    cmd = commands[sys.argv[1]]
    extra_args = sys.argv[2:] if len(sys.argv) > 2 else []
    
    subprocess.run(cmd.split() + extra_args, cwd=project_root)

