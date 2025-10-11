#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "click>=8.1.0",
#     "numpy>=1.24.0",
#     "pandas>=2.0.0",
#     "scikit-learn>=1.3.0",
#     "scipy>=1.11.0",
#     "matplotlib>=3.7.0",
#     "seaborn>=0.12.0",
#     "tqdm>=4.65.0",
#     "pyyaml>=6.0",
#     "hdbscan>=0.8.0",
# ]
# ///
"""
Shodhak CLI - Wafer Map Defect Pattern Analysis

Built with Click for a professional CLI experience
Can be run with: uv run shodhak.py <command>
"""

import click
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))


@click.group()
@click.version_option(version='0.1.0')
def cli():
    """
    Shodhak - Wafer Map Defect Pattern Analysis
    
    Discover and classify semiconductor wafer defect patterns.
    """
    pass


@cli.command()
@click.option('--max-samples', type=int, default=None, 
              help='Maximum samples to process (for quick testing)')
def preprocess(max_samples):
    """Preprocess the WM-811K dataset"""
    from preprocess import preprocess_data
    import data_loader
    
    if max_samples:
        print(f"\nQuick test mode: Processing only {max_samples} samples\n")
        original_func = data_loader.extract_wafer_maps_and_labels
        def quick_extract(*args_inner, **kwargs_inner):
            kwargs_inner['max_samples'] = max_samples
            return original_func(*args_inner, **kwargs_inner)
        data_loader.extract_wafer_maps_and_labels = quick_extract
    
    preprocess_data()


@cli.command()
def discover():
    """Discover patterns using OPTICS clustering (main feature)"""
    from pattern_discovery import main
    main()


@cli.command()
def visualize():
    """Visualize wafer maps and patterns"""
    from visualize import main
    main()


@cli.command()
def compare():
    """Compare different unsupervised clustering algorithms"""
    from clustering_comparison import compare_algorithms
    compare_algorithms()


if __name__ == "__main__":
    cli()

