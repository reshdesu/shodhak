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
from cli.commands import (
    preprocess_cmd,
    discover_cmd,
    classify_cmd,
    evaluate_cmd,
    predict_cmd,
    deep_cmd
)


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
    preprocess_cmd(max_samples)


@cli.command()
def discover():
    """Discover patterns using OPTICS clustering (unsupervised)"""
    discover_cmd()


@cli.command()
def classify():
    """Train classical ML models (Random Forest, Gradient Boosting, etc.)"""
    classify_cmd()


@cli.command()
def deep():
    """Train deep learning CNN model"""
    deep_cmd()


@cli.command()
def evaluate():
    """Run comprehensive cross-validation evaluation"""
    evaluate_cmd()


@cli.command()
def predict():
    """Predict on sample wafer maps"""
    predict_cmd()


if __name__ == "__main__":
    cli()

