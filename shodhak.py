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
@click.option('--auto-tune/--no-auto-tune', default=True, help='Auto-tune parameters for 2-5 clusters')
@click.option('--min-clusters', default=2, help='Minimum expected clusters')
@click.option('--max-clusters', default=5, help='Maximum expected clusters')
@click.option('--min-samples', default=None, type=int, help='OPTICS min_samples (None=auto)')
@click.option('--xi', default=None, type=float, help='OPTICS xi parameter (None=auto)')
def discover(auto_tune, min_clusters, max_clusters, min_samples, xi):
    """Discover patterns using OPTICS clustering (main feature)"""
    import pickle
    from pathlib import Path
    from pattern_discovery import discover_patterns
    
    click.echo("Loading preprocessed data...")
    data_file = Path('data/processed/preprocessed_data.pkl')
    
    if not data_file.exists():
        click.echo("Error: Preprocessed data not found. Run 'preprocess' first.")
        return
    
    with open(data_file, 'rb') as f:
        data = pickle.load(f)
    
    X_train = data['X_train']
    y_train = data.get('y_train', None)
    
    click.echo(f"Loaded {len(X_train)} wafer maps")
    if y_train is not None:
        click.echo(f"Using semi-supervised optimization with {len(set(y_train))} known label classes")
    else:
        click.echo("Warning: No labels found, falling back to unsupervised mode")
    click.echo()
    
    # Discover patterns with semi-supervised optimization (always use labels if available)
    model, clusters = discover_patterns(
        X_train, 
        min_samples=min_samples,
        xi=xi,
        auto_tune=auto_tune,
        expected_clusters=(min_clusters, max_clusters),
        true_labels=y_train,
        use_labels=True,  # Always use labels if available
        visualize=False
    )
    
    # Save model
    output_dir = Path('data/models/pattern_discovery')
    output_dir.mkdir(parents=True, exist_ok=True)
    model_file = output_dir / 'pattern_discovery_model.pkl'
    model.save(model_file)
    
    click.echo()
    click.echo(f"Discovered {model.n_clusters} patterns")
    click.echo(f"Model saved to {model_file}")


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

