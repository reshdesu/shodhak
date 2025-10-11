#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "click>=8.1.0",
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
    """Discover patterns using OPTICS clustering (unsupervised)"""
    from pattern_discovery import main
    main()


@cli.command()
def classify():
    """Train classical ML models (Random Forest, Gradient Boosting, etc.)"""
    from train_classical import main
    main()


@cli.command()
def deep():
    """Train deep learning CNN model"""
    from train import train_model
    train_model()


@cli.command()
def evaluate():
    """Run comprehensive cross-validation evaluation"""
    from comprehensive_evaluation import main
    main()


@cli.command()
def predict():
    """Predict on sample wafer maps"""
    from predict import main
    main()


if __name__ == "__main__":
    cli()

