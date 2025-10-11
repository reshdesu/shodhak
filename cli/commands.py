"""
Click-based CLI commands for Shodhak
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


def preprocess_cmd(max_samples=None):
    """Preprocess the dataset"""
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


def discover_cmd():
    """Discover patterns using OPTICS"""
    from pattern_discovery import main
    main()


def classify_cmd():
    """Train classical ML models"""
    from train_classical import main
    main()


def evaluate_cmd():
    """Run comprehensive evaluation"""
    from comprehensive_evaluation import main
    main()


def predict_cmd():
    """Run prediction on sample data"""
    from predict import main
    main()


def deep_cmd():
    """Train deep learning model"""
    from train import train_model
    train_model()

